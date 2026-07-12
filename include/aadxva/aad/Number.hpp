#pragma once

#include "aadxva/aad/Tape.hpp"

#include <cmath>

using namespace std;

namespace aadxva::aad {

// Active differentiable scalar. It carries a value and, when it depends on an
// independent variable, an index into the current tape. A node index of -1
// marks a constant that never touched the tape, which keeps the tape free of
// dead weight from literals and loop counters.
class Number {
public:
    Number() : value_(0.0), node_(-1) {}
    Number(double v) : value_(v), node_(-1) {}

    // Promote a plain value to an independent variable so its adjoint can be
    // read back after the reverse sweep.
    static Number variable(double v) {
        Number x;
        x.value_ = v;
        x.node_ = tape().newLeaf();
        return x;
    }

    double value() const { return value_; }
    long node() const { return node_; }
    bool isConstant() const { return node_ < 0; }

    Number& operator+=(const Number& r) { *this = *this + r; return *this; }
    Number& operator-=(const Number& r) { *this = *this - r; return *this; }
    Number& operator*=(const Number& r) { *this = *this * r; return *this; }
    Number& operator/=(const Number& r) { *this = *this / r; return *this; }

    friend Number operator+(const Number& a, const Number& b) {
        Number y(a.value_ + b.value_);
        if (a.isConstant() && b.isConstant()) return y;
        y.node_ = tape().newBinary(1.0, a.node_, 1.0, b.node_);
        return y;
    }
    friend Number operator-(const Number& a, const Number& b) {
        Number y(a.value_ - b.value_);
        if (a.isConstant() && b.isConstant()) return y;
        y.node_ = tape().newBinary(1.0, a.node_, -1.0, b.node_);
        return y;
    }
    friend Number operator*(const Number& a, const Number& b) {
        Number y(a.value_ * b.value_);
        if (a.isConstant() && b.isConstant()) return y;
        y.node_ = tape().newBinary(b.value_, a.node_, a.value_, b.node_);
        return y;
    }
    friend Number operator/(const Number& a, const Number& b) {
        double inv = 1.0 / b.value_;
        Number y(a.value_ * inv);
        if (a.isConstant() && b.isConstant()) return y;
        y.node_ = tape().newBinary(inv, a.node_, -a.value_ * inv * inv, b.node_);
        return y;
    }
    Number operator-() const {
        Number y(-value_);
        if (isConstant()) return y;
        y.node_ = tape().newUnary(-1.0, node_);
        return y;
    }

    friend Number exp(const Number& a) {
        double e = std::exp(a.value_);
        Number y(e);
        if (a.isConstant()) return y;
        y.node_ = tape().newUnary(e, a.node_);
        return y;
    }
    friend Number log(const Number& a) {
        Number y(std::log(a.value_));
        if (a.isConstant()) return y;
        y.node_ = tape().newUnary(1.0 / a.value_, a.node_);
        return y;
    }
    friend Number sqrt(const Number& a) {
        double s = std::sqrt(a.value_);
        Number y(s);
        if (a.isConstant()) return y;
        y.node_ = tape().newUnary(0.5 / s, a.node_);
        return y;
    }
    friend Number pow(const Number& a, double p) {
        Number y(std::pow(a.value_, p));
        if (a.isConstant()) return y;
        y.node_ = tape().newUnary(p * std::pow(a.value_, p - 1.0), a.node_);
        return y;
    }

    // max and min are differentiable almost everywhere. The subgradient at the
    // kink is taken from the active branch, which is standard practice for
    // pathwise Monte Carlo sensitivities where the kink set has measure zero.
    friend Number max(const Number& a, const Number& b) {
        if (a.value_ >= b.value_) {
            Number y(a.value_);
            if (a.isConstant()) return y;
            y.node_ = tape().newUnary(1.0, a.node_);
            return y;
        }
        Number y(b.value_);
        if (b.isConstant()) return y;
        y.node_ = tape().newUnary(1.0, b.node_);
        return y;
    }
    friend Number min(const Number& a, const Number& b) {
        if (a.value_ <= b.value_) {
            Number y(a.value_);
            if (a.isConstant()) return y;
            y.node_ = tape().newUnary(1.0, a.node_);
            return y;
        }
        Number y(b.value_);
        if (b.isConstant()) return y;
        y.node_ = tape().newUnary(1.0, b.node_);
        return y;
    }

    friend Number normalCdf(const Number& a);

    friend bool operator<(const Number& a, const Number& b) { return a.value_ < b.value_; }
    friend bool operator>(const Number& a, const Number& b) { return a.value_ > b.value_; }
    friend bool operator<=(const Number& a, const Number& b) { return a.value_ <= b.value_; }
    friend bool operator>=(const Number& a, const Number& b) { return a.value_ >= b.value_; }

private:
    double value_;
    long   node_;
};

// Standard normal cumulative distribution and density, provided for both plain
// doubles and active Numbers so pricing code can be templated on the scalar
// type and reused verbatim under differentiation.
inline double normalCdf(double x) {
    return 0.5 * erfc(-x * 0.70710678118654752440);
}
inline double normalPdf(double x) {
    return 0.39894228040143267794 * std::exp(-0.5 * x * x);
}

inline Number normalCdf(const Number& a) {
    Number y(normalCdf(a.value_));
    if (a.isConstant()) return y;
    y.node_ = tape().newUnary(normalPdf(a.value_), a.node_);
    return y;
}

} // namespace aadxva::aad
