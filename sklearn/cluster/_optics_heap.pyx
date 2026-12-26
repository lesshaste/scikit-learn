# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np

cimport cython
from cpython.exc cimport PyErr_CheckSignals
from libc.float cimport DBL_EPSILON, DBL_MIN
from libc.math cimport INFINITY, nearbyint, sqrt
from libcpp.queue cimport priority_queue
from libcpp.utility cimport pair
from libcpp.vector cimport vector

from sklearn.metrics._dist_metrics cimport euclidean_rdist64
from sklearn.utils._typedefs cimport intp_t, uint8_t

ctypedef pair[double, intp_t] Candidate
ctypedef pair[Candidate, intp_t] Edge


cdef inline double reachability(double squared, double core) noexcept nogil:
    # Match np.around(..., 15) after taking the maximum.
    return nearbyint(max(sqrt(squared), core) * 1e15) / 1e15


@cython.final
cdef class _Candidates:
    """A tournament on (reachability, sample index), including infinite ties."""
    cdef vector[Candidate] winners
    cdef intp_t size

    def __init__(self, intp_t n):
        cdef intp_t i
        self.size = n
        self.winners.resize(2 * n)
        for i in range(n):
            self.winners[n + i] = Candidate(INFINITY, i)
        for i in range(n - 1, 0, -1):
            self.winners[i] = min(self.winners[2 * i], self.winners[2 * i + 1])

    cdef inline void update(self, intp_t index, Candidate value) noexcept nogil:
        # Leaves start at n. Each ancestor stores the better of its children.
        cdef intp_t node = self.size + index
        while self.winners[node] != value:
            self.winners[node] = value
            if node == 1:
                break
            value = min(value, self.winners[node ^ 1])
            node //= 2

    cpdef intp_t pop(self) except -1 nogil:
        cdef intp_t point = self.winners[1].second
        # A removed leaf loses even to an unreached point.
        self.update(point, Candidate(INFINITY, self.size))
        return point

    def decrease(self, const intp_t[:] points, const double[:] distances):
        cdef intp_t point
        for point in points:
            self.update(point, Candidate(distances[point], point))


@cython.final
cdef class _Expansion:
    """Prune KD-tree nodes using an upper bound on remaining reachabilities."""
    cdef _Candidates candidates
    cdef const double[:, ::1] X
    cdef const double[:, :, ::1] bounds
    cdef const intp_t[:] ids, start, end
    cdef intp_t[::1] predecessor, order
    cdef uint8_t[::1] processed
    cdef double[::1] upper, reach
    cdef const double[::1] core
    cdef double radius, inner, outer, limit
    cdef object tree, members
    cdef intp_t last_query
    cdef Candidate best
    cdef long long budget, work
    cdef priority_queue[Edge] sources

    cdef double bound(self, intp_t source, intp_t node) except -1 nogil:
        cdef intp_t axis
        cdef double lo, hi, delta, squared = 0
        for axis in range(self.X.shape[1]):
            lo = self.bounds[0, node, axis] - self.X[source, axis]
            hi = self.X[source, axis] - self.bounds[1, node, axis]
            delta = max(0., lo, hi)
            squared += delta * delta
        return squared

    cdef bint in_radius(self, intp_t source, intp_t target) except -1 with gil:
        # At the boundary only the fitted tree can resolve membership exactly.
        # Mark members by source index to avoid clearing a mask for every row.
        if source != self.last_query:
            if self.members is None:
                self.members = np.full(len(self.order), -1, dtype=np.intp)
            row = self.X[source:source + 1]
            self.members[self.tree.query_radius(row, r=self.radius)[0]] = source
            self.last_query = source
        return self.members[target] == source

    cdef int visit(self, intp_t source, intp_t node, double lower,
                   bint nearest=False) except -1 nogil:
        """Update all improving targets or find one minimum across a gap."""
        cdef intp_t left = 2 * node + 1, right = left + 1, i, target
        cdef double left_bound, right_bound, squared, upper = 0
        cdef double distance = reachability(lower, self.core[source])
        self.work += 1
        if nearest:
            # Equal distances can still improve the target index.
            if distance > self.best.first or self.budget < 0 or self.upper[node] == 0:
                return 0
            self.budget -= 1
        elif lower > self.outer or distance >= min(self.upper[node], self.limit):
            return 0
        if left < self.upper.shape[0]:
            left_bound = self.bound(source, left)
            right_bound = self.bound(source, right)
            if nearest and right_bound < left_bound:
                left, right = right, left
                left_bound, right_bound = right_bound, left_bound
            self.visit(source, left, left_bound, nearest)
            self.visit(source, right, right_bound, nearest)
            self.upper[node] = max(self.upper[left], self.upper[right])
            return 0

        self.work += self.end[node] - self.start[node]
        if nearest:
            self.budget -= self.end[node] - self.start[node]
        for i in range(self.start[node], self.end[node]):
            target = self.ids[i]
            if self.processed[target]:
                continue
            squared = euclidean_rdist64(
                &self.X[source, 0], &self.X[target, 0], self.X.shape[1]
            )
            if squared <= self.outer:
                distance = reachability(squared, self.core[source])
                if nearest:
                    self.best = min(self.best, Candidate(distance, target))
                elif distance < self.limit and distance < self.reach[target]:
                    if squared < self.inner or self.in_radius(source, target):
                        self.relax(source, target, distance)
            upper = max(upper, self.reach[target])
        self.upper[node] = upper
        return 0

    cdef inline void relax(self, intp_t source, intp_t target,
                           double distance) noexcept nogil:
        self.reach[target] = distance
        self.predecessor[target] = source
        self.candidates.update(target, Candidate(distance, target))

    cdef int expand(self, intp_t source, bint nearest=False) except -1 nogil:
        self.visit(source, 0, 0, nearest)
        # Taking the GIL can wait for a busy Python thread, so do it rarely.
        if self.work >= 1 << 20:
            self.work = 0
            with gil:
                PyErr_CheckSignals()
        return 0

    cdef int bridge(self, intp_t count) except -1 nogil:
        """Resolve the cheapest deferred edge before the next extraction."""
        cdef intp_t rank, source, target
        cdef double bound
        cdef Edge edge
        # Negate (distance, target, source rank) for the C++ max-heap.
        # An unresolved target (-1) precedes all real targets on ties.
        for rank in range(self.sources.size(), count):
            bound = max(self.limit, reachability(0, self.core[self.order[rank]]))
            self.sources.push(Edge(Candidate(-bound, 1), -rank))
        while self.budget >= 0:
            edge = self.sources.top()
            target, rank = -edge.first.second, -edge.second
            source = self.order[rank]
            # Deletions only increase minima. A surviving witness is exact.
            if target >= 0 and not self.processed[target]:
                self.relax(source, target, -edge.first.first)
                return 0
            self.best = Candidate(INFINITY, -1)
            self.expand(source, True)
            self.sources.pop()
            self.sources.push(Edge(Candidate(-self.best.first, -self.best.second), -rank))

        # Bound the extra work by restoring all deferred edges once, in order.
        self.limit = INFINITY
        for rank in range(count):
            self.expand(self.order[rank])
        return 0

    cdef void build(self, tree, live=None):
        _, ids, nodes, self.bounds = tree.get_arrays()
        self.ids = ids if live is None else live[ids]
        self.start, self.end = nodes["idx_start"], nodes["idx_end"]
        self.upper = np.full(len(nodes), np.inf)

    cdef void rebuild(self):
        live = np.flatnonzero(np.asarray(self.processed) == 0)
        self.build(type(self.tree)(np.asarray(self.X)[live], leaf_size=12), live)

    def run(self, tree, double radius, core, reach, predecessor, order, budget=4096):
        cdef intp_t n = len(order), i, source, size = 2 * n
        cdef double margin
        self.X = tree.data
        self.tree = tree
        self.last_query = -1
        # The tree may fuse multiply-adds or compare distances before squaring.
        # Allow for rounding in both sums and the conversion. This margin
        # only decides when to query the tree at the original radius.
        self.inner = self.outer = radius * radius
        if self.outer < INFINITY:
            margin = 4 * (self.X.shape[1] + 2) * DBL_EPSILON * self.outer + DBL_MIN
            self.inner -= margin
            self.outer += margin
        self.build(tree)
        self.core, self.reach, self.predecessor = core, reach, predecessor
        self.order, self.radius = order, radius
        self.processed = np.zeros(n, dtype=np.uint8)
        self.candidates = _Candidates(n)
        self.limit = INFINITY
        if radius == INFINITY:
            # Defer long edges only for unbounded searches. The threshold
            # changes how much work is done, never which edge wins.
            self.limit = max(1e-15, 2.0 * np.median(core))
            self.budget = budget * n
        with nogil:
            for i in range(n):
                if i and self.candidates.winners[1].first > self.limit:
                    # Tighten sparse boxes at the first gap and each halving.
                    if 2 * (n - i) <= size:
                        with gil:
                            self.rebuild()
                        size = n - i
                    self.bridge(i)
                source = self.candidates.pop()
                self.order[i] = source
                self.processed[source] = True
                self.expand(source)
