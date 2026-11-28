use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

fn parse_rows(text: &str, path: &str) -> Result<Vec<Vec<String>>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    field.push('"');
                }
                '"' => in_quotes = false,
                c => field.push(c),
            }
            continue;
        }
        match c {
            '"' if field.is_empty() => in_quotes = true,
            ',' => row.push(std::mem::take(&mut field)),
            '\r' => {}
            '\n' => {
                row.push(std::mem::take(&mut field));
                if row.len() > 1 || !row[0].is_empty() {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
            }
            c => field.push(c),
        }
    }
    if in_quotes {
        return Err(Error::msg(format!("{} has an unterminated quote", path)));
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

/// Load a CSV file into a map of column name -> 1D `f32` tensor.
/// Non-numeric string columns are automatically factorized to category codes `0, 1, 2, ...`.
pub fn load_csv(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let path_str = path.as_ref().to_string_lossy();
    let text = fs::read_to_string(path.as_ref())?;
    let mut rows = parse_rows(&text, &path_str)?;
    if rows.is_empty() {
        return Err(Error::msg(format!("{} is empty", path_str)));
    }
    let header = rows.remove(0);
    if rows.is_empty() {
        return Err(Error::msg(format!("{} has no data rows", path_str)));
    }
    let names: Vec<String> = header.iter().map(|h| h.trim().to_string()).collect();
    for (i, row) in rows.iter().enumerate() {
        if row.len() != names.len() {
            return Err(Error::msg(format!(
                "{}: row {} has {} fields, expected {}",
                path_str,
                i + 2,
                row.len(),
                names.len()
            )));
        }
    }
    let mut out = BTreeMap::new();
    for (j, name) in names.iter().enumerate() {
        let parsed: Vec<Option<f32>> = rows.iter().map(|row| row[j].trim().parse().ok()).collect();
        let vals: Vec<f32> = if parsed.iter().all(|v| v.is_some()) {
            parsed.into_iter().map(|v| v.unwrap()).collect()
        } else {
            let mut seen: Vec<&str> = Vec::new();
            rows.iter()
                .map(|row| {
                    let cell = row[j].as_str();
                    let code = seen.iter().position(|&s| s == cell).unwrap_or_else(|| {
                        seen.push(cell);
                        seen.len() - 1
                    });
                    code as f32
                })
                .collect()
        };
        let n = vals.len();
        let t = Tensor::from_f32(&vals, &[n]);
        t.check()?;
        out.insert(name.clone(), t);
    }
    Ok(out)
}

/// Save named 1D (or `[N, 1]`/`[1, N]`) column tensors to a CSV file.
pub fn save_csv(columns: &[(&str, &Tensor)], path: impl AsRef<Path>) -> Result<()> {
    if columns.is_empty() {
        return Err(Error::msg("save_csv expects at least one column"));
    }
    let mut data: Vec<Vec<f32>> = Vec::with_capacity(columns.len());
    let mut n_rows: Option<usize> = None;
    for &(name, t) in columns {
        let host = t.to_host()?;
        let vals = host.to_vec_f32();
        if let Some(expected) = n_rows {
            if vals.len() != expected {
                return Err(Error::msg(format!(
                    "save_csv: column '{}' has {} rows, expected {}",
                    name,
                    vals.len(),
                    expected
                )));
            }
        } else {
            n_rows = Some(vals.len());
        }
        data.push(vals);
    }
    let rows = n_rows.unwrap_or(0);
    let mut s = columns
        .iter()
        .map(|(n, _)| *n)
        .collect::<Vec<_>>()
        .join(",");
    s.push('\n');
    for i in 0..rows {
        let row: Vec<String> = data.iter().map(|c| format!("{}", c[i])).collect();
        s.push_str(&row.join(","));
        s.push('\n');
    }
    fs::write(path, s)?;
    Ok(())
}
