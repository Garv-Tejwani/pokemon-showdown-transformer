//! Alternating regret matching+ for an unknown world and world-specific replies.
//! Mirrors value_search._solve_bayesian_matrix_game_python. All per-iteration
//! workspace is allocated once, before entering the solver loop.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type ResultTuple = (Vec<f64>, Vec<Vec<f64>>, f64);

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs).map(|(a, b)| a * b).sum()
}

fn add_scaled(dst: &mut [f64], src: &[f64], scale: f64) {
    for (out, x) in dst.iter_mut().zip(src) {
        *out += scale * x;
    }
}

struct Strategy {
    policy: Vec<f64>,
    payoff: Vec<f64>,
    // In the KL row update this stores a running mean of payoffs instead.
    regret: Vec<f64>,
    average: Vec<f64>,
}

impl Strategy {
    fn new(size: usize) -> Self {
        Self {
            policy: vec![1.0 / size as f64; size],
            payoff: vec![0.0; size],
            regret: vec![0.0; size],
            average: vec![0.0; size],
        }
    }

    fn match_regrets(&mut self) {
        let value = dot(&self.policy, &self.payoff);
        for (regret, payoff) in self.regret.iter_mut().zip(&self.payoff) {
            *regret = (*regret + (payoff - value)).max(0.0);
        }
        let mass: f64 = self.regret.iter().sum();
        if mass > 1e-12 {
            for (p, regret) in self.policy.iter_mut().zip(&self.regret) {
                *p = regret / mass;
            }
        } else {
            let uniform = 1.0 / self.policy.len() as f64;
            self.policy.fill(uniform);
        }
    }

    fn regularized_update(&mut self, log_prior: &[f64], tau: f64, t: usize) {
        let step = 2.0 / (t as f64 + 1.0);
        for (mean, payoff) in self.regret.iter_mut().zip(&self.payoff) {
            *mean = (1.0 - step) * *mean + step * payoff;
        }
        for ((logit, mean), prior) in self.policy.iter_mut().zip(&self.regret).zip(log_prior) {
            *logit = prior + mean / tau;
        }
        let max = self
            .policy
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for p in &mut self.policy {
            *p = (*p - max).exp();
        }
        let total: f64 = self.policy.iter().sum();
        for p in &mut self.policy {
            *p /= total;
        }
    }

    fn accumulate(&mut self, weight: f64) {
        add_scaled(&mut self.average, &self.policy, weight);
    }

    fn finish(&mut self, total_weight: f64) {
        if total_weight > 0.0 {
            for (p, avg) in self.policy.iter_mut().zip(&self.average) {
                *p = avg / total_weight;
            }
        }
    }
}

struct World {
    matrix: Vec<Vec<f64>>,
    weight: f64,
    col: Strategy,
}

impl World {
    fn column_payoffs(&mut self, p: &[f64]) {
        self.col.payoff.fill(0.0);
        for (row, prob) in self.matrix.iter().zip(p) {
            add_scaled(&mut self.col.payoff, row, -*prob);
        }
    }
}

fn solve_game(
    mut worlds: Vec<World>,
    iters: usize,
    log_prior: Option<Vec<f64>>,
    tau: f64,
) -> ResultTuple {
    let m = worlds[0].matrix.len();
    if m == 1 {
        // Exact response, resolving tied minima in favour of the first column.
        let mut value = 0.0;
        let mut replies = Vec::with_capacity(worlds.len());
        for world in worlds {
            let u = &world.matrix[0];
            let mut best = 0;
            for j in 1..u.len() {
                if u[j] < u[best] {
                    best = j;
                }
            }
            let mut reply = vec![0.0; u.len()];
            reply[best] = 1.0;
            replies.push(reply);
            value += world.weight * u[best];
        }
        return (vec![1.0], replies, value);
    }

    let mut row = Strategy::new(m);
    if worlds.iter().all(|w| w.col.policy.len() == 1) {
        for w in &worlds {
            for (u, r) in row.payoff.iter_mut().zip(&w.matrix) {
                *u += w.weight * r[0];
            }
        }
        if let Some(prior) = &log_prior {
            row.regularized_update(prior, tau, 1);
        } else {
            let mut best = 0;
            for i in 1..m {
                if row.payoff[i] > row.payoff[best] {
                    best = i;
                }
            }
            row.policy.fill(0.0);
            row.policy[best] = 1.0;
        }
        let value = dot(&row.policy, &row.payoff);
        return (row.policy, vec![vec![1.0]; worlds.len()], value);
    }

    let burnin = (iters / 5).max(1);
    let mut total_weight = 0.0;
    for t in 1..=iters {
        row.payoff.fill(0.0);
        for w in &worlds {
            for (u, r) in row.payoff.iter_mut().zip(&w.matrix) {
                *u += w.weight * dot(r, &w.col.policy);
            }
        }
        if let Some(prior) = &log_prior {
            row.regularized_update(prior, tau, t);
        } else {
            row.match_regrets();
        }
        // Column replies use the updated row policy, not the previous one.
        for w in &mut worlds {
            w.column_payoffs(&row.policy);
            w.col.match_regrets();
        }
        if t > burnin {
            let weight = (t - burnin) as f64;
            row.accumulate(weight);
            for w in &mut worlds {
                w.col.accumulate(weight);
            }
            total_weight += weight;
        }
    }
    row.finish(total_weight);
    let mut value = 0.0;
    let mut replies = Vec::with_capacity(worlds.len());
    for mut w in worlds {
        w.col.finish(total_weight);
        w.column_payoffs(&row.policy);
        value -= w.weight * dot(&w.col.payoff, &w.col.policy);
        replies.push(w.col.policy);
    }
    (row.policy, replies, value)
}

#[pyfunction]
#[pyo3(signature = (matrices, weights, iters, prior, prior_tau))]
pub fn solve(
    py: Python<'_>,
    matrices: Vec<Vec<Vec<f64>>>,
    mut weights: Vec<f64>,
    iters: usize,
    prior: Option<Vec<f64>>,
    prior_tau: f64,
) -> PyResult<ResultTuple> {
    let rows = matrices.first().map_or(0, Vec::len);
    if rows == 0
        || matrices.iter().any(|matrix| {
            matrix.len() != rows
                || matrix[0].is_empty()
                || matrix
                    .iter()
                    .any(|r| r.len() != matrix[0].len() || r.iter().any(|x| !x.is_finite()))
        })
    {
        return Err(PyValueError::new_err(
            "Expected nonempty finite rectangular matrices with matching row counts",
        ));
    }
    if iters == 0 || !prior_tau.is_finite() {
        return Err(PyValueError::new_err(
            "Expected positive iters and finite prior_tau",
        ));
    }
    if weights.is_empty() {
        weights.resize(matrices.len(), 1.0);
    }
    let mass: f64 = weights.iter().sum();
    if weights.len() != matrices.len()
        || !mass.is_finite()
        || mass <= 0.0
        || weights.iter().any(|w| *w < 0.0)
    {
        return Err(PyValueError::new_err("Invalid world weights"));
    }
    let mut log_prior = prior.filter(|_| prior_tau > 0.0);
    if let Some(p) = &mut log_prior {
        if p.len() != rows || p.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("Expected one finite prior per row"));
        }
        for x in p.iter_mut() {
            *x = x.max(1e-6);
        }
        let total: f64 = p.iter().sum();
        if !total.is_finite() {
            return Err(PyValueError::new_err("Prior sum overflowed"));
        }
        for x in p.iter_mut() {
            *x = (*x / total).ln();
        }
    }
    let worlds = matrices
        .into_iter()
        .zip(weights)
        .map(|(matrix, weight)| World {
            col: Strategy::new(matrix[0].len()),
            matrix,
            weight: weight / mass,
        })
        .collect();
    let result = py.detach(move || solve_game(worlds, iters, log_prior, prior_tau));
    if !result.2.is_finite() {
        return Err(PyValueError::new_err("Non-finite game value"));
    }
    Ok(result)
}
