use heatwaves::ehf::{compute_ehf_series, compute_hwmi, detect_ehf_events, detect_heatwaves};
use heatwaves::io::date_to_days;
use heatwaves::{BaselineWindow, DailySeries, HeatwaveError};

#[test]
fn ehf_rejects_fewer_than_33_days() {
    let start = date_to_days(2020, 1, 1).unwrap();
    let dates: Vec<i32> = (0..32).map(|i| start + i).collect();
    let t_max = vec![30.0; 32];
    let t_min = vec![20.0; 32];
    let series = DailySeries::new(dates, t_max, t_min).unwrap();
    let base = BaselineWindow::with_default_window(start, start + 31).unwrap();

    assert!(matches!(
        compute_ehf_series(&series, base),
        Err(HeatwaveError::InsufficientData {
            required: 33,
            actual: 32
        })
    ));
}

#[test]
fn ehf_matches_exact_hand_calculated_event() {
    let start = date_to_days(2020, 6, 1).unwrap();
    let n = 50;
    let dates: Vec<i32> = (0..n as i32).map(|i| start + i).collect();
    let mut t_max = Vec::with_capacity(n);
    let mut t_min = Vec::with_capacity(n);

    for i in 0..n {
        if i < 30 {
            let offset = (i % 5) as f64;
            t_min.push(15.0 + offset);
            t_max.push(25.0 + offset);
        } else if i < 35 {
            t_min.push(25.0);
            t_max.push(39.0);
        } else {
            t_min.push(10.0);
            t_max.push(20.0);
        }
    }

    let series = DailySeries::new(dates, t_max, t_min).unwrap();
    let baseline = BaselineWindow::with_default_window(start, start + 29).unwrap();

    let (ehf, hwmi, events) = detect_heatwaves(&series, baseline).unwrap();
    assert!((ehf.t_95 - 24.0).abs() < 1e-12);
    assert!(ehf.ehf[29].is_nan());
    assert!((ehf.dmi_3[30] - 79.0 / 3.0).abs() < 1e-12);
    assert!((ehf.dmi_30[30] - 22.0).abs() < 1e-12);
    assert!((ehf.ehf[30] - 91.0 / 9.0).abs() < 1e-12);

    assert_eq!(events.len(), 1);
    let ev = events[0];
    assert_eq!(ev.start_idx, 30);
    assert_eq!(ev.end_idx, 35);
    assert_eq!(ev.duration, 6);
    assert!(ev.peak_ehf > ev.ehf_at_start_check(&ehf.ehf));
    let expected_hwmi: f64 = hwmi.daily_magnitude[30..=35].iter().sum();
    assert!((ev.hwmi - expected_hwmi).abs() < 1e-12);
}

trait EventCheckExt {
    fn ehf_at_start_check(&self, ehf: &[f64]) -> f64;
}

impl EventCheckExt for heatwaves::HeatwaveEvent {
    fn ehf_at_start_check(&self, ehf: &[f64]) -> f64 {
        ehf[self.start_idx]
    }
}

#[test]
fn ehf_nan_breaks_streak_and_recovers_after_window() {
    let start = date_to_days(2021, 5, 1).unwrap();
    let n = 100;
    let dates: Vec<i32> = (0..n as i32).map(|i| start + i).collect();
    let mut t_max = vec![26.0; n];
    let mut t_min = vec![16.0; n];

    // Give baseline small spread so T_95 = 22.0.
    for i in 0..30 {
        let delta = (i % 3) as f64;
        t_min[i] = 15.0 + delta;
        t_max[i] = 25.0 + delta;
    }

    // First hot spell interrupted by a NaN on day 32 (leaving < 3 consecutive valid EHF days).
    for i in 30..36 {
        t_max[i] = 40.0;
        t_min[i] = 26.0;
    }
    t_max[32] = f64::NAN;

    // Second clean hot spell starting at day 70 (> 30 days after the NaN at day 32).
    for i in 70..75 {
        t_max[i] = 40.0;
        t_min[i] = 26.0;
    }

    let series = DailySeries::new(dates, t_max, t_min).unwrap();
    let baseline = BaselineWindow::with_default_window(start, start + 29).unwrap();
    let ehf = compute_ehf_series(&series, baseline).unwrap();

    assert!(ehf.ehf[32].is_nan());
    assert!(ehf.ehf[62].is_nan()); // DMI_30(62) still covers day 32
    assert!(ehf.ehf[63].is_finite()); // day 32 has exited DMI_30 window

    let events = detect_ehf_events(&series.dates, &ehf.ehf, None).unwrap();
    assert_eq!(events.len(), 1);
    assert!(events[0].start_idx >= 70);
    assert!(events[0].duration >= 5);
}

#[test]
fn ehf_calendar_gap_breaks_streak() {
    let start = date_to_days(2022, 6, 1).unwrap();
    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();

    for i in 0..45_i32 {
        if i == 32 {
            // Omit calendar day 32 to create a 1-day gap inside the heatwave.
            continue;
        }
        dates.push(start + i);
        if i < 30 {
            let delta = (i % 3) as f64;
            t_min.push(15.0 + delta);
            t_max.push(25.0 + delta);
        } else if i < 36 {
            t_min.push(26.0);
            t_max.push(40.0);
        } else {
            t_min.push(14.0);
            t_max.push(22.0);
        }
    }

    let series = DailySeries::new(dates, t_max, t_min).unwrap();
    let baseline = BaselineWindow::with_default_window(start, start + 29).unwrap();
    let ehf = compute_ehf_series(&series, baseline).unwrap();
    let events = detect_ehf_events(&series.dates, &ehf.ehf, None).unwrap();

    // Gap at calendar day 32 prevents days 30..31 and 33..35 from forming a valid 3-day EHF event.
    assert!(events.is_empty());
}

#[test]
fn hwmi_detects_threshold_events_and_rejects_degenerate_spread() {
    let start = date_to_days(2015, 1, 1).unwrap();
    let end = date_to_days(2018, 12, 31).unwrap();
    let mut dates = Vec::new();
    let mut t_max = Vec::new();
    let mut t_min = Vec::new();

    let mut spike_start_idx = 0usize;
    let spike_day = date_to_days(2018, 7, 10).unwrap();

    for d in start..=end {
        let idx = dates.len();
        if d == spike_day {
            spike_start_idx = idx;
        }
        dates.push(d);
        let (_, month, _) = heatwaves::io::days_to_date(d);
        let base_hi = 10.0 + 2.0 * f64::from(month);
        let hi = if d >= spike_day && d < spike_day + 4 {
            base_hi + 15.0
        } else {
            base_hi
        };
        t_max.push(hi);
        t_min.push(hi - 8.0);
    }

    let series = DailySeries::new(dates, t_max, t_min).unwrap();
    let base_end = date_to_days(2017, 12, 31).unwrap();
    let baseline = BaselineWindow::with_default_window(start, base_end).unwrap();

    let hwmi = compute_hwmi(&series, baseline).unwrap();
    assert_eq!(hwmi.events.len(), 1);
    assert_eq!(hwmi.events[0].start_idx, spike_start_idx);
    assert_eq!(hwmi.events[0].duration, 4);
    assert!(hwmi.peak_hwmi > 0.0);
    assert!((hwmi.total_hwmi - hwmi.events[0].magnitude).abs() < 1e-12);

    // Constant baseline T_max -> T_75 == T_25 -> DegenerateSpread.
    let flat_dates: Vec<i32> = (0..40).map(|i| start + i).collect();
    let flat = DailySeries::new(flat_dates, vec![25.0; 40], vec![15.0; 40]).unwrap();
    let flat_base = BaselineWindow::with_default_window(start, start + 39).unwrap();
    assert!(matches!(
        compute_hwmi(&flat, flat_base),
        Err(HeatwaveError::DegenerateSpread { .. })
    ));
}
