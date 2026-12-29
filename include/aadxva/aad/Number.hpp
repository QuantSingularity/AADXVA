#pragma once

#include "aadxva/aad/Tape.hpp"

#include <cmath>

namespace aadxva::aad {

class Number {
public:
    Number() : value_(0.0), node_(-1) {}
    Number(double v) : value_(v), node_(-1) {}

    static Number variable(double v) {
        Number x;
        x.value_ = v;
        x.node_ = tape().newLeaf();
        return x;
    }

    // A value computed outside the tape, with its partial derivatives to a and b.
    static Number external(double v, const Number& a, double da, const Number& b, double db) {
        Number y(v);
        if (a.isConstant() && b.isConstant()) return y;
        y.node_ = tape().newBinary(da, a.node_, db, b.node_);
        return y;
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

inline double normalCdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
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

}
