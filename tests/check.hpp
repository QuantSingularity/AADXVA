#pragma once

#include <cstdio>

// Minimal assertion helper shared by the regression and accuracy tests.
inline int failures = 0;

inline void expect(bool ok, const char* name) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

template <typename F>
inline void expectThrows(F&& f, const char* name) {
    try {
        f();
        expect(false, name);
    } catch (const std::exception&) {
        expect(true, name);
    }
}
