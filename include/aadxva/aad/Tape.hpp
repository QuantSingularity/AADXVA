#pragma once

#include <vector>
#include <cstddef>

using namespace std;

namespace aadxva::aad {

// A single record on the tape. Each node stores up to two parents and the
// local partial derivative of this node's value with respect to each parent.
// A parent index of -1 means "no parent" (the slot is unused). Independent
// variables are leaves with no parents; constants are never placed on the tape.
struct Node {
    double partial1;
    long   parent1;
    double partial2;
    long   parent2;
};

// The tape is an append only log of operations for one reverse mode sweep.
// It is intentionally minimal: recording is a single push_back, and the
// backward pass is a linear scan from the last node to the first. This makes
// it cheap enough to tape and reset once per Monte Carlo path.
class Tape {
public:
    void clear() { nodes_.clear(); }

    void reserve(size_t n) { nodes_.reserve(n); }

    size_t size() const { return nodes_.size(); }

    // Register an independent variable. Returns its node index.
    long newLeaf() {
        nodes_.push_back(Node{0.0, -1, 0.0, -1});
        return static_cast<long>(nodes_.size()) - 1;
    }

    // Register a unary operation result y = f(x) with dy/dx = partial.
    long newUnary(double partial, long parent) {
        nodes_.push_back(Node{partial, parent, 0.0, -1});
        return static_cast<long>(nodes_.size()) - 1;
    }

    // Register a binary operation result y = f(a, b).
    long newBinary(double partialA, long parentA, double partialB, long parentB) {
        nodes_.push_back(Node{partialA, parentA, partialB, parentB});
        return static_cast<long>(nodes_.size()) - 1;
    }

    // Reverse sweep: seed the adjoint of the output node with 1 and propagate
    // adjoints back to every leaf in one linear pass. Returns the full adjoint
    // vector indexed by node position.
    vector<double> computeAdjoints(long outputIndex) const {
        vector<double> adjoint(nodes_.size(), 0.0);
        if (outputIndex < 0) return adjoint;
        adjoint[static_cast<size_t>(outputIndex)] = 1.0;
        for (long k = static_cast<long>(nodes_.size()) - 1; k >= 0; --k) {
            double a = adjoint[static_cast<size_t>(k)];
            if (a == 0.0) continue;
            const Node& n = nodes_[static_cast<size_t>(k)];
            if (n.parent1 >= 0) adjoint[static_cast<size_t>(n.parent1)] += a * n.partial1;
            if (n.parent2 >= 0) adjoint[static_cast<size_t>(n.parent2)] += a * n.partial2;
        }
        return adjoint;
    }

private:
    vector<Node> nodes_;
};

// One tape per thread. Reverse mode taping is inherently stateful, so the tape
// is thread local to allow the exposure engine to parallelise over paths later
// without contention.
inline Tape& tape() {
    thread_local Tape t;
    return t;
}

} // namespace aadxva::aad
