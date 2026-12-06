/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp {

/**
 * @brief Extract the diagonal of a quadratic objective matrix if it has no off-diagonal entries.
 *
 * The input is the CSR matrix stored by the GPU optimization_problem_t, which is already
 * symmetrized to H = Q + Q^T (see optimization_problem_t::set_quadratic_objective_matrix). The
 * objective is therefore 1/2 x^T H x, its gradient is H x, and the returned entries are H_ii
 * (= 2 * d_i for a user diagonal d). They must not be doubled again.
 *
 * Off-diagonal entries whose stored value is exactly zero (for example from a skew part that
 * cancels during symmetrization) are ignored. Rows past the end of the matrix, and rows with no
 * diagonal entry, give H_ii = 0.
 *
 * @param[in] offsets CSR row offsets of H (size n_rows + 1, n_rows <= n_variables)
 * @param[in] indices CSR column indices of H
 * @param[in] values CSR values of H
 * @param[in] n_variables Number of variables in the problem
 * @param[out] diagonal Length-n_variables diagonal of H. Left empty if H is not diagonal.
 * @return true if H is a well-formed, finite, diagonal matrix
 */
template <typename i_t, typename f_t>
bool extract_hessian_diagonal(const std::vector<i_t>& offsets,
                              const std::vector<i_t>& indices,
                              const std::vector<f_t>& values,
                              i_t n_variables,
                              std::vector<f_t>& diagonal)
{
  diagonal.clear();
  if (offsets.empty() || n_variables < 0) { return false; }
  const i_t n_rows = static_cast<i_t>(offsets.size()) - 1;
  if (n_rows > n_variables || indices.size() != values.size() || offsets.front() != 0 ||
      static_cast<std::size_t>(offsets.back()) != values.size()) {
    return false;
  }

  std::vector<f_t> h_diag(static_cast<std::size_t>(n_variables), f_t(0));
  for (i_t row = 0; row < n_rows; ++row) {
    const i_t begin = offsets[row];
    const i_t end   = offsets[row + 1];
    if (begin > end) { return false; }
    for (i_t p = begin; p < end; ++p) {
      const i_t col = indices[p];
      const f_t val = values[p];
      if (col < 0 || col >= n_variables || !std::isfinite(val)) { return false; }
      if (col == row) {
        h_diag[row] += val;
      } else if (val != f_t(0)) {
        return false;
      }
    }
  }
  diagonal = std::move(h_diag);
  return true;
}

/**
 * @brief Whether a Hessian diagonal gives a convex objective for the given sense.
 *
 * Minimization needs H_ii >= 0 for all i, maximization needs H_ii <= 0.
 */
template <typename f_t>
bool hessian_diagonal_is_convex(const std::vector<f_t>& diagonal, bool maximize)
{
  for (const f_t h : diagonal) {
    if (maximize ? (h > f_t(0)) : (h < f_t(0))) { return false; }
  }
  return true;
}

}  // namespace cuopt::mathematical_optimization::pdlp
