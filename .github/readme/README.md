# CI Pipeline

The [`cicd.yml`](../workflows/cicd.yml) workflow runs on pushes and pull
requests to `main` and `develop`, and can be started by hand. See the
[root README](../../README.md) for the project overview.

| Job            | Checks                                                               |
| -------------- | -------------------------------------------------------------------- |
| `code_quality` | autoflake, Black, shellcheck and Prettier                            |
| `build_test`   | GCC and Clang with warnings as errors, `ctest` and the demo          |
| `sanitizers`   | The test suite under AddressSanitizer and UndefinedBehaviorSanitizer |
| `python`       | Bindings, demo, QuantLib cross-validation and a headless dashboard   |
| `ci_success`   | Fails if any job above failed or was cancelled                       |

Require `CI success` in branch protection.
