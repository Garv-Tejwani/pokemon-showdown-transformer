"""Equilibrium of a small zero-sum matrix game. Used to choose the opening lead."""
import numpy as np

from showdown_transformer.native_backend import native


def solve_bayesian_matrix_game(matrices, weights=None, iters=250, prior=None, prior_tau=0.0):
    """Return row strategy, world-specific replies and expected value."""
    if native is None:
        return _solve_bayesian_matrix_game_python(matrices, weights, iters, prior, prior_tau)
    # These are tiny, often ragged games. Convert once outside the regret loop.
    rows = [u.tolist() if isinstance(u, np.ndarray) else u for u in matrices]
    p, qs, value = native.solve(rows, [] if weights is None else list(weights),
                                iters, prior, prior_tau)
    return np.asarray(p), [np.asarray(q) for q in qs], value


def _solve_bayesian_matrix_game_python(matrices, weights=None, iters=250, prior=None, prior_tau=0.0):
    """Compute a (optionally KL-regularized) Bayesian Nash equilibrium across belief worlds.

    Row player (us) chooses one strategy `p` over `M` actions; in each world `w`, the opponent
    knows `w` and chooses `q_w` over `N_w` actions to minimize `p^T U_w q_w`.
    - When `prior_tau <= 0` or `prior is None`: solves the exact zero-sum Bayesian Nash
      equilibrium via Alternating Regret Matching+ with burn-in and linear averaging.
    - When `prior_tau > 0` and `prior is not None`: solves the strictly concave-convex
      KL-regularized saddle point `max_p min_{q_w} E_w[p^T U_w q_w] - prior_tau * KL(p || prior)`
      (as in DeepNash / Regularized Nash Dynamics), preventing 1-ply value noise from causing
      erratic switches while still letting real tactical value swings override the prior.
    Returns `(p_eq, q_eq_list, game_value)`.
    """
    if not matrices:
        raise ValueError("solve_bayesian_matrix_game requires at least one payoff matrix")
    mats = [np.asarray(u, dtype=np.float64) for u in matrices]
    m = mats[0].shape[0]
    if m == 0:
        raise ValueError("Payoff matrix must have at least one row action")
    w_count = len(mats)
    if weights is None:
        w = np.full(w_count, 1.0 / w_count, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    use_kl = prior is not None and float(prior_tau) > 0.0
    if use_kl:
        tau = float(prior_tau)
        p0 = np.asarray(prior, dtype=np.float64)
        p0 = np.maximum(p0, 1e-6)
        p0 = p0 / p0.sum()
        log_p0 = np.log(p0)

    if m == 1:
        p_eq = np.array([1.0], dtype=np.float64)
        q_list = []
        val = 0.0
        for wk, u in zip(w, mats):
            best_col = int(np.argmin(u[0]))
            q = np.zeros(u.shape[1], dtype=np.float64)
            q[best_col] = 1.0
            q_list.append(q)
            val += wk * float(u[0, best_col])
        return p_eq, q_list, float(val)

    # Fast exact path when every world has only 1 opponent action (e.g. forced switch).
    if all(u.shape[1] == 1 for u in mats):
        avg_row = sum(wk * u[:, 0] for wk, u in zip(w, mats))
        if use_kl:
            logits = log_p0 + avg_row / tau
            logits -= logits.max()
            p_eq = np.exp(logits)
            p_eq /= p_eq.sum()
            return p_eq, [np.array([1.0], dtype=np.float64) for _ in mats], float(p_eq @ avg_row)
        best_row = int(np.argmax(avg_row))
        p_eq = np.zeros(m, dtype=np.float64)
        p_eq[best_row] = 1.0
        return p_eq, [np.array([1.0], dtype=np.float64) for _ in mats], float(avg_row[best_row])

    if use_kl:
        # Exact KL-regularized saddle point via damped Dual Averaging (row) + RM+ (col).
        regret_cols = [np.zeros(u.shape[1], dtype=np.float64) for u in mats]
        avg_p = np.zeros(m, dtype=np.float64)
        avg_qs = [np.zeros(u.shape[1], dtype=np.float64) for u in mats]
        p = p0.copy()
        qs = [np.full(u.shape[1], 1.0 / u.shape[1], dtype=np.float64) for u in mats]
        u_row_avg = np.zeros(m, dtype=np.float64)
        burnin = max(1, iters // 5)
        weight_sum = 0.0

        for t in range(1, iters + 1):
            u_row = np.zeros(m, dtype=np.float64)
            for wk, u, q in zip(w, mats, qs):
                u_row += wk * (u @ q)
            # Linearly weighted running average of opponent payoff vector for smooth convergence
            step_w = 2.0 / (t + 1.0)
            u_row_avg = (1.0 - step_w) * u_row_avg + step_w * u_row
            logits = log_p0 + u_row_avg / tau
            logits -= logits.max()
            p = np.exp(logits)
            p /= p.sum()

            for idx, (u, r_col) in enumerate(zip(mats, regret_cols)):
                u_col = -(p @ u)
                v_col = float(qs[idx] @ u_col)
                r_new = np.maximum(r_col + (u_col - v_col), 0.0)
                regret_cols[idx] = r_new
                cs = r_new.sum()
                qs[idx] = (r_new / cs) if cs > 1e-12 else np.full(u.shape[1], 1.0 / u.shape[1], dtype=np.float64)

            if t > burnin:
                tw = float(t - burnin)
                avg_p += tw * p
                for idx in range(w_count):
                    avg_qs[idx] += tw * qs[idx]
                weight_sum += tw

        p_eq = avg_p / weight_sum if weight_sum > 0 else p
        q_eqs = [aq / weight_sum if weight_sum > 0 else q for aq, q in zip(avg_qs, qs)]
        game_value = sum(float(wk * (p_eq @ u @ q)) for wk, u, q in zip(w, mats, q_eqs))
        return p_eq, q_eqs, float(game_value)

    # Unregularized Alternating Regret Matching+
    regret_row = np.zeros(m, dtype=np.float64)
    regret_cols = [np.zeros(u.shape[1], dtype=np.float64) for u in mats]
    avg_p = np.zeros(m, dtype=np.float64)
    avg_qs = [np.zeros(u.shape[1], dtype=np.float64) for u in mats]

    p = np.full(m, 1.0 / m, dtype=np.float64)
    qs = [np.full(u.shape[1], 1.0 / u.shape[1], dtype=np.float64) for u in mats]
    burnin = max(1, iters // 5)
    weight_sum = 0.0

    for t in range(1, iters + 1):
        # Row player update against current opponent strategies
        u_row = np.zeros(m, dtype=np.float64)
        for wk, u, q in zip(w, mats, qs):
            u_row += wk * (u @ q)
        v_row = float(p @ u_row)
        regret_row = np.maximum(regret_row + (u_row - v_row), 0.0)
        rs = regret_row.sum()
        p = (regret_row / rs) if rs > 1e-12 else np.full(m, 1.0 / m, dtype=np.float64)

        # Column players (one per world) update against new row strategy (alternating)
        for idx, (u, r_col) in enumerate(zip(mats, regret_cols)):
            u_col = -(p @ u)
            v_col = float(qs[idx] @ u_col)
            r_new = np.maximum(r_col + (u_col - v_col), 0.0)
            regret_cols[idx] = r_new
            cs = r_new.sum()
            qs[idx] = (r_new / cs) if cs > 1e-12 else np.full(u.shape[1], 1.0 / u.shape[1], dtype=np.float64)

        if t > burnin:
            tw = float(t - burnin)
            avg_p += tw * p
            for idx in range(w_count):
                avg_qs[idx] += tw * qs[idx]
            weight_sum += tw

    p_eq = avg_p / weight_sum if weight_sum > 0 else p
    q_eqs = [aq / weight_sum if weight_sum > 0 else q for aq, q in zip(avg_qs, qs)]
    game_value = sum(float(wk * (p_eq @ u @ q)) for wk, u, q in zip(w, mats, q_eqs))
    return p_eq, q_eqs, float(game_value)


def solve_matrix_game(U, iters=250):
    """Solve a single `M x N` zero-sum matrix game via Regret Matching+.

    Returns `(row_policy, col_policy, game_value)`.
    """
    p_eq, q_eqs, val = solve_bayesian_matrix_game([U], iters=iters)
    return p_eq, q_eqs[0], val
