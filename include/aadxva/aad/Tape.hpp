#pragma once

#include <vector>
#include <cstddef>

using namespace std;

namespace aadxva::aad {

struct Node {
    double partial1;
    long   parent1;
    double partial2;
    long   parent2;
};

class Tape {
public:
    void clear() { nodes_.clear(); }

    void reserve(size_t n) { nodes_.reserve(n); }

    size_t size() const { return nodes_.size(); }

    long newLeaf() {
        nodes_.push_back(Node{0.0, -1, 0.0, -1});
        return static_cast<long>(nodes_.size()) - 1;
    }

    long newUnary(double partial, long parent) {
        nodes_.push_back(Node{partial, parent, 0.0, -1});
        return static_cast<long>(nodes_.size()) - 1;
    }

    long newBinary(double partialA, long parentA, double partialB, long parentB) {
        nodes_.push_back(Node{partialA, parentA, partialB, parentB});
        return static_cast<long>(nodes_.size()) - 1;
    }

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

inline Tape& tape() {
    thread_local Tape t;
    return t;
}

}
