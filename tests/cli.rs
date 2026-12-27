use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use heatwaves::io::{date_to_days, days_to_date, write_daily_csv_path};
use heatwaves::DailySeries;

#[derive(Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }
    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(v) => v,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }
    fn as_num(&self) -> f64 {
        match self {
            Self::Num(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }
    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn parse_root(mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("trailing bytes at offset {}", self.pos));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| "unexpected EOF".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::Str),
            b't' => self.expect_literal(b"true", JsonVal::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonVal::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!("unexpected byte {other:#x} at {}", self.pos)),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "truncated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => return Err(format!("unsupported escape at {}", self.pos)),
                    }
                }
                c if c < 0x20 => return Err(format!("unescaped control char at {}", self.pos)),
                c => out.push(c as char),
            }
        }
        Err("unclosed JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| format!("utf8 error: {e}"))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| format!("invalid number '{s}'"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number '{s}'"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

fn build_synthetic_series(start: i32, end: i32) -> DailySeries {
    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();
    let (start_year, _, _) = days_to_date(start);

    for (idx, d) in (start..=end).enumerate() {
        let (year, month, day) = days_to_date(d);
        let year_idx = (year - start_year) as f64;
        let seasonal = 24.0 - 9.0 * ((f64::from(month) - 7.0) * 0.52).cos();
        let noise = ((idx as f64 * 1.37).sin()) * 2.5 + ((idx as f64 * 0.41).cos()) * 1.2;
        let spike = if month == 7 && (12..=17).contains(&day) && year >= start_year + 4 {
            8.0 + 0.5 * year_idx
        } else {
            0.0
        };
        let hi = seasonal + 0.15 * year_idx + noise + spike;
        let lo = hi - 9.0;
        dates.push(d);
        t_max.push(hi);
        t_min.push(lo);
    }

    DailySeries::new(dates, t_max, t_min).unwrap()
}

#[test]
fn cli_analyze_parses_typed_json_rejects_alias_and_uses_exact_30y_default() {
    let bin = env!("CARGO_BIN_EXE_heatwaves");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir().join(format!("heatwaves-cli-test-{unique}"));
    fs::create_dir_all(&tmp_dir).unwrap();

    // Series starts mid-year (2010-07-01) and spans > 30 years through 2042-12-31.
    let csv_path = tmp_dir.join("daily.csv");
    let json_path = tmp_dir.join("report.json");
    let series = build_synthetic_series(
        date_to_days(2010, 7, 1).unwrap(),
        date_to_days(2042, 12, 31).unwrap(),
    );
    write_daily_csv_path(&csv_path, &series).unwrap();
    let original_csv_bytes = fs::read(&csv_path).unwrap();

    // Aliasing --out to --input must fail without modifying the CSV (including hard link).
    let hardlink_path = tmp_dir.join("daily_hardlink.csv");
    fs::hard_link(&csv_path, &hardlink_path).unwrap();
    for alias in [&csv_path, &hardlink_path] {
        let alias_run = Command::new(bin)
            .args([
                "analyze",
                "--input",
                csv_path.to_str().unwrap(),
                "--out",
                alias.to_str().unwrap(),
            ])
            .output()
            .expect("run aliased CLI");
        assert!(!alias_run.status.success(), "aliased --out must fail");
        assert_eq!(fs::read(&csv_path).unwrap(), original_csv_bytes);
    }

    // Run without --baseline-end -> must default to exact 30th anniversary minus 1 day (2040-06-30).
    let out = Command::new(bin)
        .args([
            "analyze",
            "--input",
            csv_path.to_str().unwrap(),
            "--out",
            json_path.to_str().unwrap(),
            "--gpd-quantile",
            "0.95",
        ])
        .output()
        .expect("run heatwaves CLI");
    assert!(
        out.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(&json_path).expect("read JSON report");
    let root = JsonParser::new(&json_text)
        .parse_root()
        .expect("strict RFC-8259 JSON parse");
    let obj = root.as_obj();

    assert_eq!(obj["rows"].as_num() as usize, series.len());
    let base = obj["baseline"].as_obj();
    assert_eq!(base["start_date"].as_str(), "2010-07-01");
    assert_eq!(base["end_date"].as_str(), "2040-06-30");
    assert_eq!(base["window_half_width"].as_num() as usize, 15);

    let ehf = obj["ehf"].as_obj();
    assert!(ehf["t_95"].as_num() > 20.0);
    assert_eq!(
        ehf["event_count"].as_num() as usize,
        ehf["events"].as_arr().len()
    );
    assert!(ehf["event_count"].as_num() >= 1.0);

    let hwmi = obj["hwmi"].as_obj();
    assert!(hwmi["t_75_ref"].as_num() > hwmi["t_25_ref"].as_num());
    assert!(hwmi["peak_hwmi"].as_num() > 0.0);

    let gpd = obj["gpd"].as_obj();
    assert!(gpd["n_exceedances"].as_num() >= 100.0);
    assert!(gpd["sigma"].as_num() > 0.0);

    let trend = obj["trend"].as_obj();
    assert_eq!(trend["series"].as_str(), "annual_max_t_max");
    assert_eq!(trend["n_years"].as_num() as usize, 33);
    assert!(trend["sen_slope"].as_num() > 0.0);
    assert!(trend["p_value"].as_num() >= 0.0 && trend["p_value"].as_num() <= 1.0);

    // Invalid subcommand fails cleanly with exit code 2.
    let bad = Command::new(bin)
        .arg("unknown")
        .output()
        .expect("run invalid subcommand");
    assert_eq!(bad.status.code(), Some(2));

    let _ = fs::remove_dir_all(&tmp_dir);
}
