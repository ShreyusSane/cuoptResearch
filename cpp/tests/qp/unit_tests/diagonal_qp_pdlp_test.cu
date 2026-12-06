/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

/**
 * PDLP path for diagonal-Q QPs: Hessian diagonal extraction, convexity check, and solve routing.
 */

#include <utilities/common_utils.hpp>
#include <utilities/copy_helpers.hpp>
#include <utilities/inline_lp_test_utils.hpp>

#include <pdlp/utilities/diagonal_hessian.hpp>

#include <cuopt/mathematical_optimization/pdlp/solver_settings.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>

#include <raft/core/handle.hpp>

#include <gtest/gtest.h>

#include <limits>
#include <vector>

namespace cuopt::mathematical_optimization {

namespace {
// Non-template wrappers: gtest macros split their argument on the commas of template argument
// lists and braced initializers, so the checks below call these instead.
bool extract(const std::vector<int>& offsets,
             const std::vector<int>& indices,
             const std::vector<double>& values,
             int n_variables,
             std::vector<double>& diag)
{
  return pdlp::extract_hessian_diagonal<int, double>(offsets, indices, values, n_variables, diag);
}
bool is_convex(const std::vector<double>& diag, bool maximize)
{
  return pdlp::hessian_diagonal_is_convex<double>(diag, maximize);
}
}  // namespace

TEST(diagonal_hessian, extracts_diagonal_with_missing_entries)
{
  // 4 variables, H = diag(2, 0, 6, 0): row 1 is empty, row 3 is past the end of the CSR.
  const std::vector<int> offsets{0, 1, 1, 2};
  const std::vector<int> indices{0, 2};
  const std::vector<double> values{2.0, 6.0};
  std::vector<double> diag;
  ASSERT_TRUE(extract(offsets, indices, values, 4, diag));
  EXPECT_EQ(diag, (std::vector<double>{2.0, 0.0, 6.0, 0.0}));
}

TEST(diagonal_hessian, ignores_explicit_zero_off_diagonal)
{
  const std::vector<int> offsets{0, 2, 3};
  const std::vector<int> indices{0, 1, 1};
  const std::vector<double> values{4.0, 0.0, 1.0};
  std::vector<double> diag;
  ASSERT_TRUE(extract(offsets, indices, values, 2, diag));
  EXPECT_EQ(diag, (std::vector<double>{4.0, 1.0}));
}

TEST(diagonal_hessian, rejects_off_diagonal_and_malformed)
{
  std::vector<double> diag;
  // Nonzero off-diagonal entry.
  EXPECT_FALSE((extract({0, 2, 3}, {0, 1, 1}, {4.0, 1.0, 1.0}, 2, diag)));
  EXPECT_TRUE(diag.empty());
  // More rows than variables.
  EXPECT_FALSE((extract({0, 1, 2}, {0, 1}, {1.0, 1.0}, 1, diag)));
  // Column index out of range.
  EXPECT_FALSE((extract({0, 1}, {3}, {1.0}, 2, diag)));
  // Non-finite value.
  EXPECT_FALSE((extract({0, 1}, {0}, {std::numeric_limits<double>::infinity()}, 1, diag)));
  // Offsets inconsistent with the value count.
  EXPECT_FALSE((extract({0, 2}, {0}, {1.0}, 1, diag)));
}

TEST(diagonal_hessian, convexity_depends_on_sense)
{
  EXPECT_TRUE((is_convex({2.0, 0.0}, false)));
  EXPECT_FALSE((is_convex({2.0, -1.0}, false)));
  EXPECT_TRUE((is_convex({-2.0, 0.0}, true)));
  EXPECT_FALSE((is_convex({-2.0, 1.0}, true)));
}

// HS21 without its -100 constant: min 0.01 x1^2 + x2^2, optimum 0.04 at (2, 0).
constexpr const char* hs21_lp = R"LP(
Minimize
  obj: [ 0.02 x1 ^ 2 + 2 x2 ^ 2 ] / 2
Subject To
  c1: 10 x1 - x2 >= 10
Bounds
  2 <= x1 <= 50
  -50 <= x2 <= 50
End
)LP";

optimization_problem_solution_t<int, double> solve_inline(raft::handle_t& handle,
                                                          const char* lp,
                                                          method_t method)
{
  auto problem    = cuopt::test::parse_inline_lp(lp);
  auto settings   = pdlp_solver_settings_t<int, double>();
  settings.method = method;
  if (method == method_t::PDLP) { settings.set_optimality_tolerance(1e-8); }
  return solve_lp(&handle, problem, settings);
}

method_t solved_by(const optimization_problem_solution_t<int, double>& solution)
{
  return solution.get_additional_termination_information().solved_by;
}

TEST(diagonal_qp_pdlp, hs21_solved_by_pdlp)
{
  raft::handle_t handle;
  auto solution = solve_inline(handle, hs21_lp, method_t::PDLP);

  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(solution), method_t::PDLP);
  EXPECT_NEAR(solution.get_objective_value(), 0.04, 1e-5);

  auto x = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  EXPECT_NEAR(x[0], 2.0, 1e-5);
  EXPECT_NEAR(x[1], 0.0, 1e-5);
}

// Same problem as two_variable_test: PDLP must agree with barrier.
TEST(diagonal_qp_pdlp, matches_barrier)
{
  constexpr const char* lp = R"LP(
Minimize
  obj: -8 x1 - 16 x2 + [ 2 x1 ^ 2 + 8 x2 ^ 2 ] / 2
Subject To
  c1: x1 + x2 >= 5
Bounds
  0 <= x1 <= 10
  0 <= x2 <= 10
End
)LP";
  raft::handle_t handle;
  auto pdlp    = solve_inline(handle, lp, method_t::PDLP);
  auto barrier = solve_inline(handle, lp, method_t::Barrier);

  ASSERT_EQ(pdlp.get_termination_status(), pdlp_termination_status_t::Optimal);
  ASSERT_EQ(barrier.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(pdlp), method_t::PDLP);
  EXPECT_NEAR(pdlp.get_objective_value(), -32.0, 1e-5);
  EXPECT_NEAR(pdlp.get_objective_value(), barrier.get_objective_value(), 1e-5);

  auto x_pdlp    = cuopt::host_copy(pdlp.get_primal_solution(), handle.get_stream());
  auto x_barrier = cuopt::host_copy(barrier.get_primal_solution(), handle.get_stream());
  ASSERT_EQ(x_pdlp.size(), x_barrier.size());
  for (size_t j = 0; j < x_pdlp.size(); ++j) {
    EXPECT_NEAR(x_pdlp[j], x_barrier[j], 1e-4) << "variable " << j;
  }
}

// x2 has no quadratic term (H_22 = 0). min x1^2 - x1 + x2 s.t. x1 + x2 >= 1:
// for x1 < 1 the objective is (x1 - 1)^2, so the optimum is x = (1, 0) with objective 0.
TEST(diagonal_qp_pdlp, zero_diagonal_entry)
{
  constexpr const char* lp = R"LP(
Minimize
  obj: - x1 + x2 + [ 2 x1 ^ 2 ] / 2
Subject To
  c1: x1 + x2 >= 1
Bounds
  -10 <= x1 <= 10
  0 <= x2 <= 10
End
)LP";
  raft::handle_t handle;
  auto solution = solve_inline(handle, lp, method_t::PDLP);

  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(solution), method_t::PDLP);
  EXPECT_NEAR(solution.get_objective_value(), 0.0, 1e-5);

  auto x = cuopt::host_copy(solution.get_primal_solution(), handle.get_stream());
  EXPECT_NEAR(x[0], 1.0, 1e-4);
  EXPECT_NEAR(x[1], 0.0, 1e-4);
}

// PDLP counterpart of lp_parser_solve.qp_maximize_duals.
// maximize 4 x1 + x2 - 0.5 (x1^2 + x2^2) s.t. x1 + x2 = 1, x >= 0
// Optimal: x = (1, 0), obj = 3.5, y = 3, z = (0, -2).
TEST(diagonal_qp_pdlp, maximize_duals)
{
  constexpr const char* lp = R"LP(
Maximize
  obj: 4 x1 + x2 + [ - x1 ^ 2 - x2 ^ 2 ] / 2
Subject To
  eq1: x1 + x2 = 1
Bounds
  x1 >= 0
  x2 >= 0
End
)LP";
  raft::handle_t handle;
  auto solution = solve_inline(handle, lp, method_t::PDLP);

  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(solution), method_t::PDLP);
  EXPECT_NEAR(solution.get_objective_value(), 3.5, 1e-5);

  auto stream = handle.get_stream();
  auto x      = cuopt::host_copy(solution.get_primal_solution(), stream);
  auto y      = cuopt::host_copy(solution.get_dual_solution(), stream);
  auto z      = cuopt::host_copy(solution.get_reduced_cost(), stream);
  ASSERT_EQ(x.size(), 2u);
  ASSERT_EQ(y.size(), 1u);
  ASSERT_EQ(z.size(), 2u);
  EXPECT_NEAR(x[0], 1.0, 1e-4);
  EXPECT_NEAR(x[1], 0.0, 1e-4);
  EXPECT_NEAR(y[0], 3.0, 1e-4);
  EXPECT_NEAR(z[0], 0.0, 1e-4);
  EXPECT_NEAR(z[1], -2.0, 1e-4);
}

// An off-diagonal Q term is not eligible: PDLP was requested, barrier solves it.
TEST(diagonal_qp_pdlp, off_diagonal_falls_back_to_barrier)
{
  constexpr const char* lp = R"LP(
Minimize
  obj: -6 x1 - 8 x2 + [ 2 x1 ^ 2 + 4 x1 * x2 + 4 x2 ^ 2 ] / 2
Subject To
  c1: x1 + x2 <= 10
Bounds
  -100 <= x1 <= 100
  -100 <= x2 <= 100
End
)LP";
  raft::handle_t handle;
  auto solution = solve_inline(handle, lp, method_t::PDLP);

  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(solution), method_t::Barrier);
  EXPECT_NEAR(solution.get_objective_value(), -10.0, 1e-5);
}

// Without an explicit PDLP request (default Concurrent), QPs keep going to barrier.
TEST(diagonal_qp_pdlp, default_method_uses_barrier)
{
  raft::handle_t handle;
  auto solution = solve_inline(handle, hs21_lp, method_t::Concurrent);

  ASSERT_EQ(solution.get_termination_status(), pdlp_termination_status_t::Optimal);
  EXPECT_EQ(solved_by(solution), method_t::Barrier);
  EXPECT_NEAR(solution.get_objective_value(), 0.04, 1e-5);
}

}  // namespace cuopt::mathematical_optimization
