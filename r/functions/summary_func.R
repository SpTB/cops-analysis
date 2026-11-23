summary_plots <- function(tx, type = "performance", groupby, vars = NULL, save_png = FALSE,
                          results_dir = cops_r_results_root, width = 6, height = 4,
                          dpi = 300, reward_sample_rate = 500,
                          reward_count_prefix = "nSamples",
                          reward_col = "blue", col = NULL, col_spread = 0.75,
                          single_plot = FALSE, nrow = 1, ncol = NULL,
                          legend_pos = NULL, legend_title = NULL,
                          ylab = NULL, xlab = "",
                          n_boot = 2000, seed = NULL) {
  nrow_missing <- missing(nrow)
  ncol_missing <- missing(ncol)
  type_missing <- missing(type)
  groupby_quo <- rlang::enquo(groupby)
  
  if (rlang::quo_is_missing(groupby_quo)) {
    stop("`groupby` is required.", call. = FALSE)
  }
  
  if (!exists("trial_plot", mode = "function")) {
    stop("trial_plot() not found. Source functions/plot_func.R first.", call. = FALSE)
  }
  
  if (is.null(vars)) {
    type <- match.arg(tolower(type), choices = c("performance", "bias"))
    plot_vars <- switch(
      type,
      performance = c("inBoundsFrac", "meanDistDeg", "nRewardSec", "isTracking"),
      bias = c(
        "peakTrackFrac",
        "firstTrackPeakTarget",
        "saccPeakFrac",
        "trackGaussSpecificBiasDeg"
      )
    )
  } else {
    type <- if (isTRUE(type_missing)) "custom" else validate_summary_plot_type_label(type)
    plot_vars <- validate_summary_plot_vars(vars)
  }
  y_labels <- make_summary_plot_y_labels(ylab, plot_vars)
  
  if ("nRewardSec" %in% plot_vars && !"nRewardSec" %in% names(tx)) {
    reward_cols <- c("nRewardEvents", "nSamples")
    missing_reward_cols <- setdiff(reward_cols, names(tx))
    
    if (length(missing_reward_cols) > 0) {
      stop(
        paste0(
          "Missing columns needed to calculate `nRewardSec`: ",
          paste(missing_reward_cols, collapse = ", ")
        ),
        call. = FALSE
      )
    }
    
    tx <- tx %>%
      dplyr::mutate(nRewardSec = .data[["nRewardEvents"]] / (.data[["nSamples"]] / reward_sample_rate))
  }
  
  groupby_expr <- rlang::quo_get_expr(groupby_quo)
  use_default_groupby <- is.logical(groupby_expr) &&
    length(groupby_expr) == 1 &&
    is.na(groupby_expr)
  
  if (use_default_groupby) {
    groupby_quo <- rlang::quo(backgroundNoiseLvl)
  }
  
  groupby_name <- rlang::as_name(groupby_quo)
  split_by_noise <- groupby_name != "backgroundNoiseLvl"
  plot_group_name <- if (isTRUE(single_plot)) "monkey_anon" else "monkey"
  plot_group_sym <- rlang::sym(plot_group_name)
  legend_title_text <- if (is.null(legend_title)) groupby_name else legend_title
  required_cols <- unique(c(
    "date",
    plot_group_name,
    "backgroundNoiseLvl",
    groupby_name,
    plot_vars,
    if ("nRewardSec" %in% plot_vars) reward_count_prefix
  ))
  missing_cols <- setdiff(required_cols, names(tx))
  
  if (length(missing_cols) > 0) {
    stop(
      paste0("Missing required columns: ", paste(missing_cols, collapse = ", ")),
      call. = FALSE
    )
  }
  
  date_range <- make_summary_plot_date_range(tx$date)
  save_dir <- file.path(results_dir, date_range, type, groupby_name)
  hline_width <- if (exists("lw", inherits = TRUE)) get("lw", inherits = TRUE) else 1.15
  reference_lines <- c(
    peakTrackFrac = 0.5,
    firstTrackPeakTarget = 0.5,
    saccPeakFrac = 0.5,
    trackGaussSpecificBiasDeg = 0
  )
  
  if (isTRUE(save_png)) {
    dir.create(save_dir, recursive = TRUE, showWarnings = FALSE)
  }

  groupby_legend_labels <- function(data) {
    group_values <- data[[groupby_name]]
    group_levels <- if (is.factor(group_values)) {
      levels(droplevels(group_values))
    } else {
      as.character(sort(unique(group_values[!is.na(group_values)])))
    }

    stats::setNames(group_levels, group_levels)
  }
  
  make_plot <- function(data, plot_var) {
    var_sym <- rlang::sym(plot_var)
    legend_args <- if (isTRUE(single_plot)) {
      list(
        legend_by = "group_color",
        legend_title = legend_title_text,
        legend_labels = groupby_legend_labels(data)
      )
    } else {
      list()
    }
    
    if (plot_var == "nRewardSec") {
      if (!exists("bootstrap_family_grouped", mode = "function")) {
        stop("bootstrap_family_grouped() not found. Source functions/bootstrap_func.R first.", call. = FALSE)
      }
      
      if (!exists("pool_plot", mode = "function")) {
        stop("pool_plot() not found. Source functions/plot_func.R first.", call. = FALSE)
      }
      
      reward_summary <- bootstrap_family_grouped(
        data,
        value_prefix = "nRewardSec",
        count_prefix = reward_count_prefix,
        group_cols = c(plot_group_name, groupby_name),
        n_boot = n_boot,
        seed = seed
      )
      reward_plot_col <- if (!is.null(col)) col else reward_col
      
      p <- rlang::inject(
        pool_plot(
          reward_summary,
          nRewardSec,
          !!plot_group_sym,
          !!groupby_quo,
          keep_fct_labels = isTRUE(single_plot) && is.factor(data[[groupby_name]]),
          col = reward_plot_col,
          col_spread = col_spread,
          !!!legend_args
        )
      )
    } else {
      p <- rlang::inject(
        trial_plot(
          data,
          !!var_sym,
          !!plot_group_sym,
          !!groupby_quo,
          col = col,
          col_spread = col_spread,
          !!!legend_args
        )
      )
    }

    p <- p + ggplot2::labs(x = xlab)

    if (!is.null(y_labels)) {
      p <- p + ggplot2::labs(y = y_labels[[plot_var]])
    }
    
    if (plot_var %in% names(reference_lines)) {
      p <- p +
        ggplot2::geom_hline(
          yintercept = reference_lines[[plot_var]],
          linetype = "dashed",
          linewidth = hline_width
        )
    }
    
    if (!isTRUE(single_plot) && !is.null(legend_pos)) {
      p <- p + ggplot2::theme(legend.position = legend_pos)
    }
    
    p
  }
  
  save_plot <- function(plot, plot_file) {
    ggplot2::ggsave(
      filename = plot_file,
      plot = plot,
      width = width,
      height = height,
      dpi = dpi
    )
  }
  
  save_combined_plot <- function(plot, plot_file, plot_count) {
    layout <- resolve_summary_plot_layout(
      plot_count = plot_count,
      nrow = nrow,
      ncol = ncol,
      nrow_missing = nrow_missing,
      ncol_missing = ncol_missing
    )
    
    ggplot2::ggsave(
      filename = plot_file,
      plot = plot,
      width = width * layout$ncol,
      height = height * layout$nrow,
      dpi = dpi
    )
  }
  
  if (!split_by_noise) {
    out <- stats::setNames(vector("list", length(plot_vars)), plot_vars)
    
    for (plot_var in plot_vars) {
      p <- make_plot(tx, plot_var)
      out[[plot_var]] <- p
      
      if (isTRUE(save_png) && !isTRUE(single_plot)) {
        save_plot(p, file.path(save_dir, paste0(plot_var, ".png")))
      }
    }
    
    if (isTRUE(single_plot)) {
      combined <- combine_summary_plots(
        out,
        nrow = nrow,
        ncol = ncol,
        nrow_missing = nrow_missing,
        ncol_missing = ncol_missing,
        legend_pos = legend_pos
      )
      
      if (isTRUE(save_png)) {
        save_combined_plot(combined, file.path(save_dir, "combined.png"), length(out))
      }
      
      return(combined)
    }
    
    return(out)
  }
  
  bg_levels <- make_summary_background_levels(tx$backgroundNoiseLvl)
  out <- stats::setNames(vector("list", length(bg_levels)), names(bg_levels))
  
  for (bg_name in names(bg_levels)) {
    bg_value <- bg_levels[[bg_name]]
    data_bg <- tx[as.character(tx$backgroundNoiseLvl) == bg_value, , drop = FALSE]
    out[[bg_name]] <- stats::setNames(vector("list", length(plot_vars)), plot_vars)
    
    for (plot_var in plot_vars) {
      p <- make_plot(data_bg, plot_var)
      out[[bg_name]][[plot_var]] <- p
      
      if (isTRUE(save_png) && !isTRUE(single_plot)) {
        save_plot(p, file.path(save_dir, paste0(bg_name, "_", plot_var, ".png")))
      }
    }
    
    if (isTRUE(single_plot)) {
      combined <- combine_summary_plots(
        out[[bg_name]],
        nrow = nrow,
        ncol = ncol,
        nrow_missing = nrow_missing,
        ncol_missing = ncol_missing,
        legend_pos = legend_pos
      )
      out[[bg_name]] <- combined
      
      if (isTRUE(save_png)) {
        save_combined_plot(combined, file.path(save_dir, paste0(bg_name, "_combined.png")), length(plot_vars))
      }
    }
  }
  
  out
}

combine_summary_plots <- function(plots, nrow = 1, ncol = NULL,
                                  nrow_missing = missing(nrow),
                                  ncol_missing = missing(ncol),
                                  legend_pos = NULL) {
  plot_count <- length(plots)
  
  if (plot_count == 0L) {
    stop("No plots to combine.", call. = FALSE)
  }

  layout <- resolve_summary_plot_layout(
    plot_count = plot_count,
    nrow = nrow,
    ncol = ncol,
    nrow_missing = nrow_missing,
    ncol_missing = ncol_missing
  )
  legend_pos <- if (is.null(legend_pos)) "bottom" else legend_pos
  
  if (requireNamespace("patchwork", quietly = TRUE)) {
    return(
      patchwork::wrap_plots(plots, nrow = layout$nrow, ncol = layout$ncol, guides = "collect") &
        ggplot2::theme(legend.position = legend_pos)
    )
  }

  stop(
    "`single_plot = TRUE` with one shared legend requires patchwork to be installed.",
    call. = FALSE
  )
}

resolve_summary_plot_layout <- function(plot_count, nrow = 1, ncol = NULL,
                                        nrow_missing = missing(nrow),
                                        ncol_missing = missing(ncol)) {
  validate_layout_value <- function(value, name) {
    if (
      !is.numeric(value) ||
        length(value) != 1L ||
        is.na(value) ||
        value < 1
    ) {
      stop(sprintf("`%s` must be a positive number.", name), call. = FALSE)
    }

    as.integer(value)
  }

  if (isTRUE(nrow_missing) && isTRUE(ncol_missing)) {
    nrow <- 1L
    ncol <- plot_count
  } else if (isTRUE(ncol_missing)) {
    nrow <- validate_layout_value(nrow, "nrow")
    ncol <- ceiling(plot_count / nrow)
  } else if (isTRUE(nrow_missing)) {
    ncol <- validate_layout_value(ncol, "ncol")
    nrow <- ceiling(plot_count / ncol)
  } else {
    nrow <- validate_layout_value(nrow, "nrow")
    ncol <- validate_layout_value(ncol, "ncol")

    if (nrow * ncol < plot_count) {
      stop("`nrow * ncol` must be large enough for all panels.", call. = FALSE)
    }
  }

  list(nrow = as.integer(nrow), ncol = as.integer(ncol))
}

make_summary_background_levels <- function(background_noise_lvl) {
  background_noise_lvl <- background_noise_lvl[!is.na(background_noise_lvl)]

  if (length(background_noise_lvl) == 0L) {
    stop("`backgroundNoiseLvl` must contain at least one non-missing value.", call. = FALSE)
  }

  bg_values <- if (is.factor(background_noise_lvl)) {
    levels(droplevels(background_noise_lvl))
  } else if (is.numeric(background_noise_lvl)) {
    sort(unique(background_noise_lvl))
  } else {
    sort(unique(as.character(background_noise_lvl)))
  }

  bg_values <- as.character(bg_values)
  stats::setNames(bg_values, make.names(paste0("bg", bg_values), unique = TRUE))
}

validate_summary_plot_vars <- function(vars) {
  if (!is.character(vars) || length(vars) == 0L || any(is.na(vars)) || any(!nzchar(vars))) {
    stop("`vars` must be a non-empty character vector of column names.", call. = FALSE)
  }

  duplicated_vars <- unique(vars[duplicated(vars)])

  if (length(duplicated_vars) > 0L) {
    stop(
      paste0("`vars` contains duplicate columns: ", paste(duplicated_vars, collapse = ", ")),
      call. = FALSE
    )
  }

  unname(vars)
}

validate_summary_plot_type_label <- function(type) {
  if (!is.character(type) || length(type) != 1L || is.na(type) || !nzchar(type)) {
    stop("`type` must be a single non-empty string.", call. = FALSE)
  }

  type
}

make_summary_plot_y_labels <- function(ylab, plot_vars) {
  if (is.null(ylab)) {
    return(NULL)
  }

  if (!is.character(ylab) || length(ylab) == 0L || any(is.na(ylab))) {
    stop("`ylab` must be a non-missing character vector.", call. = FALSE)
  }

  label_names <- names(ylab)
  has_label_names <- !is.null(label_names) && any(nzchar(label_names))

  if (has_label_names) {
    missing_labels <- setdiff(plot_vars, label_names)

    if (length(missing_labels) > 0L) {
      stop(
        paste0(
          "`ylab` is missing labels for: ",
          paste(missing_labels, collapse = ", ")
        ),
        call. = FALSE
      )
    }

    return(stats::setNames(as.character(ylab[plot_vars]), plot_vars))
  }

  if (length(ylab) != length(plot_vars)) {
    stop(
      sprintf(
        "`ylab` must have %d labels for `%s`; got %d.",
        length(plot_vars),
        paste(plot_vars, collapse = ", "),
        length(ylab)
      ),
      call. = FALSE
    )
  }

  stats::setNames(as.character(ylab), plot_vars)
}

make_summary_plot_date_range <- function(dates) {
  dates <- as.Date(dates)
  dates <- dates[!is.na(dates)]
  
  if (length(dates) == 0) {
    stop("`tx$date` must contain at least one non-missing date.", call. = FALSE)
  }
  
  first_date <- min(dates)
  last_date <- max(dates)
  date_fmt <- if (format(first_date, "%Y") == format(last_date, "%Y")) {
    "%b%d"
  } else {
    "%Y%b%d"
  }
  
  first_label <- format(first_date, date_fmt)
  last_label <- format(last_date, date_fmt)
  
  if (identical(first_label, last_label)) {
    first_label
  } else {
    paste0(first_label, last_label)
  }
}
