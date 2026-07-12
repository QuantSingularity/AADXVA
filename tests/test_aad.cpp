#include "aadxva/aad/Number.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace std;
using namespace aadxva::aad;

static int failures = 0;

static void check(const char* name, double got, double expected, double tol) {
    double err = fabs(got - expected);
    bool ok = err <= tol;
    printf("  [%s] %-28s got=%+.10f expected=%+.10f err=%.2e\n",
           ok ? "PASS" : "FAIL", name, got, expected, err);
    if (!ok) ++failures;
}

int main() {
    printf("AAD reverse mode validation\n");

    // f(x, y) = x*y + exp(x) - log(y), analytic gradient known in closed form.
    {
        tape().clear();
        Number x = Number::variable(1.3);
        Number y = Number::variable(2.1);
        Number f = x * y + exp(x) - log(y);
        auto adj = tape().computeAdjoints(f.node());
        double dfdx = adj[static_cast<size_t>(x.node())];
        double dfdy = adj[static_cast<size_t>(y.node())];
        check("f value", f.value(), 1.3 * 2.1 + exp(1.3) - log(2.1), 1e-12);
        check("df/dx", dfdx, 2.1 + exp(1.3), 1e-10);
        check("df/dy", dfdy, 1.3 - 1.0 / 2.1, 1e-10);
    }

    // Black-Scholes call price and delta via a single reverse sweep, checked
    // against the closed form delta N(d1).
    {
        double S = 100.0, K = 105.0, r = 0.02, sigma = 0.25, T = 1.5;
        tape().clear();
        Number s = Number::variable(S);
        Number vol = Number::variable(sigma);
        Number sqrtT(std::sqrt(T));
        Number d1 = (log(s / Number(K)) + Number((r + 0.5 * sigma * sigma) * T)) / (vol * sqrtT);
        Number d2 = d1 - vol * sqrtT;
        Number price = s * normalCdf(d1) - Number(K * std::exp(-r * T)) * normalCdf(d2);
        auto adj = tape().computeAdjoints(price.node());
        double delta = adj[static_cast<size_t>(s.node())];
        double d1v = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
        check("BS delta", delta, normalCdf(d1v), 1e-9);
    }

    // Cross check every partial of a small function against central differences.
    {
        auto g = [](double a, double b, double c) {
            return std::sqrt(a) * std::exp(b) + std::pow(c, 3.0) - a * b * c;
        };
        double a = 0.7, b = 0.4, c = 1.2, h = 1e-6;
        tape().clear();
        Number A = Number::variable(a), B = Number::variable(b), C = Number::variable(c);
        Number G = sqrt(A) * exp(B) + pow(C, 3.0) - A * B * C;
        auto adj = tape().computeAdjoints(G.node());
        check("dg/da", adj[static_cast<size_t>(A.node())], (g(a + h, b, c) - g(a - h, b, c)) / (2 * h), 1e-5);
        check("dg/db", adj[static_cast<size_t>(B.node())], (g(a, b + h, c) - g(a, b - h, c)) / (2 * h), 1e-5);
        check("dg/dc", adj[static_cast<size_t>(C.node())], (g(a, b, c + h) - g(a, b, c - h)) / (2 * h), 1e-5);
    }

    printf(failures == 0 ? "ALL AAD TESTS PASSED\n" : "AAD TESTS FAILED: %d\n", failures);
    return failures == 0 ? 0 : 1;
}
