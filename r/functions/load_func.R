load_monkey_csv = function(datestr_ka, datestr_ly = '', filetype) {
  if (datestr_ly == '') datestr_ly = datestr_ka
  
  x1 = read_csv(cops_data_path("ka_csv", paste0("kaki_", datestr_ka, "_", filetype, ".csv")))
  x2 = read_csv(cops_data_path("ly_csv", paste0("lychee_", datestr_ly, "_", filetype, ".csv")))
  x1$monkey = 'kaki'
  x2$monkey = 'lychee'
  x = bind_rows(x1, x2)
  x$date <- as.Date(x$sessionDate, format = "%d-%b-%Y")
  
  x
}

add_px2deg_cols = function(x) {
  px_cols = names(x)[endsWith(names(x), "Px")]
  if (length(px_cols) == 0) return(x)
  
  if (!exists("px2deg", mode = "function")) {
    stop("px2deg() not found. Source functions/calc_func.R before using px2deg = TRUE.", call. = FALSE)
  }
  
  px2deg_func = get("px2deg", mode = "function")
  deg_cols = sub("Px$", "Deg", px_cols)
  x[deg_cols] = lapply(x[px_cols], px2deg_func)
  
  x
}

load_sums = function(datestr_ka, datestr_ly = '', px2deg = TRUE) {
  x = load_monkey_csv(datestr_ka, datestr_ly, "day_trialAgg")
  if (px2deg) x = add_px2deg_cols(x)
  
  x
}

load_trials = function(datestr_ka, datestr_ly = '', px2deg = TRUE) {
  t = load_monkey_csv(datestr_ka, datestr_ly, "day_trials")
  t$backgroundNoiseLvl = as.factor(as.character(t$backgroundNoiseLvl))
  t$gauss_center_idx = as.factor(as.character(t$gauss_center_idx - 1))
  t <- t %>%
    arrange(monkey, date, sessionNo, trialNo) %>%
    group_by(monkey, date) %>%
    mutate(
      trialNo_day = row_number(),
      sessionNo = as.factor(floor((trialNo_day - 1) / 120) + 1)
    ) %>%
    ungroup()
  
  t$gauss_scalar = as.factor(as.character(t$gauss_scalar))
  t$gauss_center_idx = as.factor(as.character(t$gauss_center_idx))
  t <- t %>%
  #  filter(backgroundNoiseLvl != "0") %>%
    mutate(
      gauss_center_idx = factor(
        gauss_center_idx,
        levels = 1:4,
        labels = c("top-left", "top-right", "bottom-left", "bottom-right")
      )
    )
  
  if (px2deg) t = add_px2deg_cols(t)
  
  t
}

load_iri = function(datestr_ka, datestr_ly = '') {
  load_monkey_csv(datestr_ka, datestr_ly, "day_iri")
}

load_pars = function(datestr_ka, datestr_ly = '') {
  load_monkey_csv(datestr_ka, datestr_ly, "day_pars")
}
