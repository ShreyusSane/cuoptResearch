/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

#include <utilities/cuda_helpers.cuh>
#include <utilities/macros.cuh>
#include <utilities/type_2.hpp>

#include <thrust/tuple.h>
#include <raft/util/cuda_utils.cuh>

namespace cuopt::mathematical_optimization::pdlp {

template <typename f_t>
HDI f_t
halpern_blend(f_t reflected, f_t current, f_t initial, f_t weight, f_t reflection_coefficient)
{
  const f_t relaxed =
    reflection_coefficient * reflected + (f_t(1.0) - reflection_coefficient) * current;
  return weight * relaxed + (f_t(1.0) - weight) * initial;
}

template <typename f_t>
struct primal_reflected_projection {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_projection(const f_t* scalar,
                              const f_t* halpern_weight,
                              f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds)
  {
    const f_t next         = current_primal - *scalar_ * (objective - Aty);
    const f_t next_clamped = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
    const f_t reflected    = f_t(2.0) * next_clamped - current_primal;
    return {
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

/**
 * Proximal primal step for a diagonal Hessian h (objective c^T x + 1/2 sum_i h_i x_i^2).
 *
 * PDHG's primal step minimizes (c - A^T y)^T x + 1/2 sum_i h_i x_i^2 + 1/(2 tau) ||x - x_k||^2 over
 * the bounds. With a diagonal Hessian this splits per variable, and the exact minimizer is
 *   x_next = clamp((x_k - tau * (c - A^T y)) / (1 + tau * h), lower, upper).
 * For h = 0 this is the LP step. The bound multiplier (reduced cost c + h x_next - A^T y) follows
 * from the optimality condition: (1 + tau * h) * (x_next - unclamped) / tau.
 */
template <typename f_t>
struct diagonal_qp_primal_step_t {
  f_t unclamped;
  f_t clamped;
  f_t reduced_cost;
};

template <typename f_t, typename f_t2>
HDI diagonal_qp_primal_step_t<f_t> diagonal_qp_primal_prox_step(
  f_t current_primal, f_t objective, f_t Aty, f_t2 bounds, f_t hessian, f_t step_size)
{
  const f_t denominator = f_t(1.0) + step_size * hessian;
  const f_t next        = (current_primal - step_size * (objective - Aty)) / denominator;
  const f_t clamped     = raft::max<f_t>(raft::min<f_t>(next, bounds.y), bounds.x);
  return {next, clamped, denominator * (clamped - next) / step_size};
}

// Diagonal-QP counterpart of primal_reflected_projection: returns {reflected, halpern blend}.
template <typename f_t>
struct primal_reflected_projection_qp {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_projection_qp(const f_t* scalar,
                                 const f_t* halpern_weight,
                                 f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds, f_t hessian)
  {
    const auto step = diagonal_qp_primal_prox_step<f_t, f_t2>(
      current_primal, objective, Aty, bounds, hessian, *scalar_);
    const f_t reflected = f_t(2.0) * step.clamped - current_primal;
    return {
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

// Diagonal-QP counterpart of primal_reflected_major_projection:
// returns {next primal, reduced cost (dual slack), reflected, halpern blend}.
template <typename f_t>
struct primal_reflected_major_projection_qp {
  using f_t2 = typename type_2<f_t>::type;
  primal_reflected_major_projection_qp(const f_t* scalar,
                                       const f_t* halpern_weight,
                                       f_t reflection_coefficient)
    : scalar_{scalar},
      halpern_weight_{halpern_weight},
      reflection_coefficient_{reflection_coefficient}
  {
  }
  HDI thrust::tuple<f_t, f_t, f_t, f_t> operator()(
    f_t current_primal, f_t initial_primal, f_t objective, f_t Aty, f_t2 bounds, f_t hessian)
  {
    cuopt_assert(*scalar_ != f_t(0.0), "Scalar can't be 0");
    const auto step = diagonal_qp_primal_prox_step<f_t, f_t2>(
      current_primal, objective, Aty, bounds, hessian, *scalar_);
    const f_t reflected = f_t(2.0) * step.clamped - current_primal;
    return {
      step.clamped,
      step.reduced_cost,
      reflected,
      halpern_blend(
        reflected, current_primal, initial_primal, *halpern_weight_, reflection_coefficient_)};
  }
  const f_t* scalar_;
  const f_t* halpern_weight_;
  f_t reflection_coefficient_;
};

}  // namespace cuopt::mathematical_optimization::pdlp
