# Install

=== "Python"

    ```bash
    pip install "git+https://github.com/kxu-stat/lowrankbandit.git#subdirectory=python"
    ```

    Python 3.11 or later. The package needs only numpy and scipy, which pip installs with it.

=== "R"

    ```r
    # install.packages("remotes")
    remotes::install_github("kxu-stat/lowrankbandit", subdir = "R")
    ```

    R 4.0 or later, with Rcpp and RcppEigen. The solvers are in C++, compiled at installation, which needs Rtools on
    Windows and the Xcode command line tools on macOS.

## From a copy of the repository

=== "Python"

    ```bash
    git clone https://github.com/kxu-stat/lowrankbandit.git
    pip install ./lowrankbandit/python
    ```

=== "R"

    ```bash
    git clone https://github.com/kxu-stat/lowrankbandit.git
    R CMD INSTALL lowrankbandit/R
    ```

## Checking the installation

The tests run both algorithms on six small cases and compare every arm chosen and every estimate with stored
values, which are the same for the two languages.

=== "Python"

    ```bash
    pip install pytest
    pytest lowrankbandit/python/tests
    ```

=== "R"

    ```bash
    cd lowrankbandit/R/tests
    Rscript test_against_python.R
    ```

## Next

[Getting started](getting-started.md) runs a complete example. The [examples](examples/index.md) can also be run
in the browser on Colab, without installing anything.
