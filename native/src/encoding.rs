//! V4's twelve Pokémon rows. Keep float64 intermediates as in the Python
//! reference, then let NumPy perform the final float16 rounding once.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashMap;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<V3Rows>()
}

type Dict<'py> = Bound<'py, PyDict>;
type RowInput<'py> = (usize, Dict<'py>, bool, u64, bool, Option<Dict<'py>>);
type Lookup = HashMap<String, HashMap<String, f64>>;

#[pyclass(frozen)]
struct V3Rows {
    vocab: Lookup,
    chart: Lookup,
    immune: HashMap<String, String>,
}

// Intern the fixed dictionary keys once rather than allocating Python strings
// for each of the hundreds of fields read in a simulated position.
macro_rules! field {
    ($d:expr, $key:literal, $default:expr) => {
        match $d.get_item(pyo3::intern!($d.py(), $key))? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => $default,
        }
    };
}

#[derive(Default)]
struct Move {
    name: String,
    kind: Option<String>,
    category: String,
    power: f64,
    pp: f64,
}

#[derive(Default)]
struct Mon {
    item: String,
    ability: String,
    status: String,
    types: Vec<String>,
    base: [f64; 6],
    boost: [f64; 7],
    moves: Vec<Move>,
    speed: (f64, f64),
    present: bool,
}

fn boosted(s: f64) -> f64 {
    if s >= 0.0 {
        (2.0 + s) / 2.0
    } else {
        2.0 / (2.0 - s)
    }
}

fn faster((lo, hi): (f64, f64), (other_lo, other_hi): (f64, f64)) -> f64 {
    if hi <= lo || other_hi <= other_lo {
        return 0.5;
    }
    let integral =
        |x: f64| (x.max(other_lo).min(other_hi) - other_lo).powi(2) / (2.0 * (other_hi - other_lo));
    (integral(hi) - integral(lo) + (hi - other_hi.max(lo)).max(0.0)) / (hi - lo)
}

impl Mon {
    fn stat(&self, i: usize) -> f64 {
        (2.0 * self.base[i] + 57.0) * boosted(self.boost[i])
    }

    fn read(d: &Dict<'_>, tailwind: bool) -> PyResult<Self> {
        let base = [
            field!(d, "base_atk", 0.),
            field!(d, "base_spa", 0.),
            field!(d, "base_def", 0.),
            field!(d, "base_spd", 0.),
            field!(d, "base_spe", 0.),
            field!(d, "base_hp", 0.),
        ];
        let boost = [
            field!(d, "atk_boost", 0.),
            field!(d, "spa_boost", 0.),
            field!(d, "def_boost", 0.),
            field!(d, "spd_boost", 0.),
            field!(d, "spe_boost", 0.),
            field!(d, "accuracy_boost", 0.),
            field!(d, "evasion_boost", 0.),
        ];
        let item: String = field!(d, "item", String::new());
        let ability: String = field!(d, "ability", String::new());
        let status: String = field!(d, "status", String::new());
        let types: String = field!(d, "types", String::new());
        let effect: String = field!(d, "effect", String::new());
        let mut factor = boosted(boost[4]) * if tailwind { 2. } else { 1. };
        if status == "par" {
            factor *= 0.5;
        }
        if item == "choicescarf" {
            factor *= 1.5;
        }
        if matches!(effect.as_str(), "quarkdrivespe" | "protosynthesisspe") {
            factor *= 1.5;
        }
        let speed = (
            (2. * base[4] + 36.) * factor,
            (2. * base[4] + 99.) * 1.1 * factor,
        );

        let mut moves = Vec::new();
        if let Some(list) = d.get_item(pyo3::intern!(d.py(), "moves"))? {
            for entry in list.try_iter()? {
                let m = entry?.cast_into::<PyDict>()?;
                let current: f64 = field!(m, "current_pp", 0.);
                let maximum: f64 = field!(m, "max_pp", 1.);
                moves.push(Move {
                    name: field!(m, "name", String::new()),
                    kind: field!(m, "move_type", None),
                    category: field!(m, "category", String::new()),
                    power: field!(m, "base_power", 0.),
                    pp: (current / maximum.max(1.)).min(1.),
                });
            }
        }
        moves.sort_by(|a, b| a.name.cmp(&b.name));
        let mut types: Vec<String> = types.split_whitespace().map(String::from).collect();
        types.sort();
        Ok(Self {
            item,
            ability,
            status,
            types,
            base,
            boost,
            moves,
            speed,
            present: !d.is_empty(),
        })
    }
}

impl V3Rows {
    fn index(&self, field: &str, key: &str) -> f64 {
        if key.is_empty() {
            return 0.;
        }
        self.vocab
            .get(field)
            .and_then(|map| map.get(key))
            .copied()
            .unwrap_or(1.)
    }

    fn effectiveness(&self, kind: &str, defender: &Mon) -> f64 {
        if self
            .immune
            .get(&defender.ability)
            .is_some_and(|k| k == kind)
            || (kind == "ground" && defender.item == "airballoon")
        {
            return 0.;
        }
        let Some(row) = self.chart.get(kind) else {
            return 1.;
        };
        defender
            .types
            .iter()
            .filter(|k| *k != "notype")
            .map(|k| row.get(k).copied().unwrap_or(1.))
            .product()
    }

    // These match the model's approximate mechanics.damage inputs. Actual search
    // transitions are still generated by poke-engine.
    fn damage(&self, mv: &Move, a: &Mon, d: &Mon) -> f64 {
        if mv.power == 0. || mv.category == "status" || !d.present {
            return 0.;
        }
        let physical = mv.category == "physical";
        let attack = match mv.name.as_str() {
            "bodypress" => a.stat(2),
            "foulplay" => d.stat(0),
            _ => a.stat(if physical { 0 } else { 1 }),
        };
        let targets_def =
            physical || matches!(mv.name.as_str(), "psyshock" | "psystrike" | "secretsword");
        let defence = d.stat(if targets_def { 2 } else { 3 });
        let mut modifier = match &mv.kind {
            Some(kind) => {
                let stab = kind != "notype" && a.types.contains(kind);
                self.effectiveness(kind, d) * if stab { 1.5 } else { 1.0 }
            }
            // Mirrors the reference comparison of two missing type names.
            None => f64::from(self.immune.contains_key(&d.ability)),
        };
        if a.item == "lifeorb" {
            modifier *= 1.3;
        } else if (physical && a.item == "choiceband") || (!physical && a.item == "choicespecs") {
            modifier *= 1.5;
        }
        if physical && a.status == "brn" && mv.name != "facade" {
            modifier *= 0.5;
        }
        if !targets_def && d.item == "assaultvest" {
            modifier /= 1.5;
        }
        (0.84 * mv.power * attack / defence + 2.) * modifier * 0.925 / (2. * d.base[5] + 162.)
    }
}

#[pymethods]
impl V3Rows {
    #[new]
    fn new(
        names: Vec<String>,
        chart: HashMap<(String, String), f64>,
        immune: HashMap<String, String>,
    ) -> Self {
        let mut vocab = Lookup::new();
        for (i, token) in names.iter().enumerate() {
            if let Some((field, key)) = token.split_once(':') {
                vocab
                    .entry(field.into())
                    .or_default()
                    .insert(key.into(), i as f64);
            }
        }
        let mut multipliers = Lookup::new();
        for ((attack, defend), value) in chart {
            multipliers.entry(attack).or_default().insert(defend, value);
        }
        Self {
            vocab,
            chart: multipliers,
            immune,
        }
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<RowInput<'py>>,
        tail_own: bool,
        tail_opp: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let mut mons: [Mon; 12] = std::array::from_fn(|_| Mon::default());
        // Empty active slots still have a default speed range in mechanics.speed_range.
        for (i, wind) in [(0, tail_own), (6, tail_opp)] {
            let factor = if wind { 2.0 } else { 1.0 };
            mons[i].speed = (36.0 * factor, 99.0 * 1.1 * factor);
        }
        // One numeric block per Pokémon: mon_num[60], mon_cat[8], mon_moves[4].
        let mut data = [[0.0_f64; 72]; 12];
        for (i, d, seen, vol, tera, exact) in rows {
            if i >= 12 {
                return Err(PyValueError::new_err("Invalid Pokémon row"));
            }
            let mon = Mon::read(&d, if i < 6 { tail_own } else { tail_opp })?;
            let health: f64 = field!(d, "hp_pct", 0.);
            let level: f64 = field!(d, "lvl", 100.);
            let nums = &mut data[i];
            nums[0..4].copy_from_slice(&[
                health,
                level / 100.,
                f64::from(seen),
                f64::from(health == 0.),
            ]);
            for j in 0..6 {
                nums[4 + j] = mon.base[j] / 200.;
            }
            for j in 0..7 {
                nums[10 + j] = mon.boost[j] / 6.;
            }
            for (j, mv) in mon.moves.iter().take(4).enumerate() {
                nums[17 + j] = mv.pp;
                nums[68 + j] = self.index("move", &mv.name);
            }
            nums[21] = mon.moves.len().min(4) as f64 / 4.;
            nums[22] = mon.speed.0 / 500.;
            nums[23] = mon.speed.1 / 500.;
            for bit in 0..24 {
                nums[29 + bit] = ((vol >> bit) & 1) as f64;
            }
            nums[53] = f64::from(tera);
            if let Some(stats) = exact {
                for (j, key) in ["atk", "spa", "def", "spd", "spe", "hp"].iter().enumerate() {
                    if mon.base[j] > 0. {
                        if let Some(value) = stats.get_item(*key)? {
                            let baseline = 2. * mon.base[j] + if j == 5 { 162. } else { 57. };
                            nums[54 + j] = (value.extract::<f64>()? - baseline) / 200.;
                        }
                    }
                }
            }
            let name: String = field!(d, "name", String::new());
            let tera_type: String = field!(d, "tera_type", String::new());
            let effect: String = field!(d, "effect", String::new());
            nums[60..68].copy_from_slice(&[
                self.index("species", &name),
                self.index("item", &mon.item),
                self.index("ability", &mon.ability),
                self.index("type", mon.types.first().map_or("notype", String::as_str)),
                self.index("type", mon.types.get(1).map_or("notype", String::as_str)),
                self.index("type", &tera_type),
                self.index("status", &mon.status),
                self.index("effect", &effect),
            ]);
            mons[i] = mon;
        }
        for (i, m) in mons.iter().enumerate() {
            if !m.present {
                continue;
            }
            let r = &mons[if i < 6 { 6 } else { 0 }];
            let danger = r
                .types
                .iter()
                .filter(|k| *k != "notype")
                .map(|k| self.effectiveness(k, m))
                .fold(0., f64::max);
            let taken = r
                .moves
                .iter()
                .map(|mv| self.damage(mv, r, m))
                .fold(0., f64::max);
            let dealt = m
                .moves
                .iter()
                .map(|mv| self.damage(mv, m, r))
                .fold(0., f64::max);
            let frac = (taken / data[i][0].max(0.01)).min(2.);
            data[i][24..29].copy_from_slice(&[
                faster(m.speed, r.speed),
                danger / 4.,
                taken.min(2.),
                frac,
                dealt.min(2.),
            ]);
        }
        PyBytes::new_with(py, 12 * 72 * 8, |bytes| {
            for (slot, x) in bytes
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(data.iter().flatten())
            {
                *slot = x.to_ne_bytes();
            }
            Ok(())
        })
    }
}
