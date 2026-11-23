trial_palette <- function(col, levels, level_name = "group", col_spread = 0.75) {
  if (is.null(col)) {
    return(stats::setNames(scales::hue_pal()(length(levels)), levels))
  }

  if (!is.character(col) || length(col) < 1L || any(is.na(col))) {
    stop("`col` must be an R color name, hex color, or color vector.", call. = FALSE)
  }

  if (
    !is.numeric(col_spread) ||
      length(col_spread) != 1L ||
      is.na(col_spread) ||
      col_spread < 0 ||
      col_spread > 1
  ) {
    stop("`col_spread` must be a number between 0 and 1.", call. = FALSE)
  }

  mix_color <- function(color, mix_with = "white", amount = 0.45) {
    color_rgb <- grDevices::col2rgb(color)
    mix_rgb <- grDevices::col2rgb(mix_with)
    mixed_rgb <- (1 - amount) * color_rgb + amount * mix_rgb
    grDevices::rgb(mixed_rgb[1, ] / 255, mixed_rgb[2, ] / 255, mixed_rgb[3, ] / 255)
  }

  named_palettes <- list(
    red = c("#f4a3a3", "#de4b4b", "#d62728", "#a50f15", "#67000d"),
    blue = c("#9ecae1", "#4292c6", "#1f77b4", "#08519c", "#08306b"),
    green = c("#a1d99b", "#41ab5d", "#2ca02c", "#238b45", "#005a32")
  )

  single_color <- length(col) == 1L && !(tolower(col) %in% names(named_palettes))

  tryCatch(
    grDevices::col2rgb(col),
    error = function(e) {
      stop(
        sprintf(
          "`col` contains invalid color values for %s: %s",
          level_name,
          paste(col, collapse = ", ")
        ),
        call. = FALSE
      )
    }
  )

  if (length(col) == 1L && tolower(col) %in% names(named_palettes)) {
    col <- named_palettes[[tolower(col)]]
  } else if (length(col) == 1L) {
    col <- c(mix_color(col, amount = col_spread), col)
  }

  if (length(levels) == 0L) {
    return(stats::setNames(character(), character()))
  }

  if (length(levels) == 1L) {
    one_col <- if (single_color) {
      col[[2]]
    } else {
      col[[ceiling(length(col) / 2)]]
    }

    return(stats::setNames(one_col, levels))
  }

  stats::setNames(grDevices::colorRampPalette(col)(length(levels)), levels)
}

plot_setting <- function(name, default) {
  value <- get0(name, inherits = TRUE, ifnotfound = default)

  if (!is.numeric(value) || length(value) != 1L || is.na(value)) {
    return(default)
  }

  value
}

theme_poster <- function(axis_text_size = plot_setting("txt_ax", 18),
                         axis_title_size = plot_setting("txt_axtit", 22),
                         legend_text_size = plot_setting("txt_leg", 18),
                         legend_title_size = axis_title_size,
                         strip_text_size = axis_title_size,
                         line_width = max(0.6, plot_setting("lw", 1.15) * 0.55),
                         base_family = "") {
  ggplot2::theme_classic(
    base_size = axis_text_size,
    base_family = base_family
  ) +
    ggplot2::theme(
      axis.line = ggplot2::element_line(linewidth = line_width, color = "black"),
      axis.ticks = ggplot2::element_line(linewidth = line_width, color = "black"),
      axis.ticks.length = grid::unit(4, "pt"),
      axis.text = ggplot2::element_text(size = axis_text_size, color = "black"),
      axis.title = ggplot2::element_text(size = axis_title_size, color = "black"),
      legend.text = ggplot2::element_text(size = legend_text_size, color = "black"),
      legend.title = ggplot2::element_text(size = legend_title_size, color = "black"),
      legend.key = ggplot2::element_blank(),
      legend.background = ggplot2::element_blank(),
      strip.background = ggplot2::element_blank(),
      strip.text = ggplot2::element_text(size = strip_text_size, face = "bold", color = "black"),
      plot.title = ggplot2::element_text(size = axis_title_size * 1.15, face = "bold", color = "black"),
      plot.margin = ggplot2::margin(8, 10, 8, 8)
    )
}

day_plot <- function(data, var) {
  var_name <- as_name(enquo(var))
  
  xt <- data %>%
    pivot_wider(
      id_cols = c(date, monkey),
      names_from = stat,
      values_from = all_of(var_name)
    )
  
  ggplot(
    xt,
    aes(x = date, y = .data[["mean"]],
        color = monkey, fill = monkey)
  ) +
    geom_ribbon(
      aes(
        ymin = .data[["mean"]] - 2 * .data[["se"]],
        ymax = .data[["mean"]] + 2 * .data[["se"]]
      ),
      alpha = 0.2,
      color = NA
    ) +
    geom_line(linewidth=1.15) +
    geom_point(size=4)+
    theme_poster() +
    labs(y = var_name)
}
trial_plot<- function(data, var, group, group_color = NULL, group_facet = NULL,
                      col = NULL, col_spread = 0.75,
                      legend_title = NULL, legend_labels = NULL,
                      legend_by = c("interaction", "group_color"),
                      lines = FALSE) {
  group_quo <- enquo(group)
  group_color_quo <- enquo(group_color)
  group_facet_quo <- enquo(group_facet)
  legend_by <- match.arg(legend_by)
  if (!is.logical(lines) || length(lines) != 1L || is.na(lines)) {
    stop("`lines` must be TRUE or FALSE.", call. = FALSE)
  }
  has_color <- !quo_is_null(group_color_quo)
  has_facet <- !quo_is_null(group_facet_quo)
  facet_groups <- if (has_facet) list(group_facet_quo) else list()
  facet_label <- if (has_facet) {
    facet_name <- as_label(group_facet_quo)
    facet_name <- gsub("([a-z0-9])([A-Z])", "\\1 \\2", facet_name)
    facet_name <- gsub("[^[:alnum:]]+", " ", facet_name)
    tolower(strsplit(trimws(facet_name), "\\s+")[[1]][1])
  } else {
    NULL
  }

  add_facets <- function(p) {
    if (has_facet) {
      p +
        facet_wrap(
          vars(!!group_facet_quo),
          labeller = labeller(.default = function(values) paste(facet_label, values))
        ) +
        theme(strip.background = element_blank())
    } else {
      p
    }
  }

  apply_legend_labels <- function(default_labels, breaks) {
    if (is.null(legend_labels)) {
      return(default_labels)
    }

    label_names <- names(legend_labels)
    has_label_names <- !is.null(label_names) && any(nzchar(label_names))

    if (has_label_names) {
      missing_labels <- setdiff(breaks, label_names)

      if (length(missing_labels) > 0) {
        stop(
          paste0(
            "`legend_labels` is missing labels for: ",
            paste(missing_labels, collapse = ", ")
          ),
          call. = FALSE
        )
      }

      stats::setNames(as.character(legend_labels[breaks]), breaks)
    } else {
      if (length(legend_labels) != length(breaks)) {
        stop(
          sprintf(
            "`legend_labels` must have %d values; got %d.",
            length(breaks),
            length(legend_labels)
          ),
          call. = FALSE
        )
      }

      stats::setNames(as.character(legend_labels), breaks)
    }
  }
  
  if (!has_color) {
    tab <- data %>%
      group_by(!!group_quo, !!!facet_groups) %>%
      summarise(
        m  = mean({{ var }}, na.rm = TRUE),
        sd = sd({{ var }}, na.rm = TRUE),
        se = sd / sqrt(n()),
        n  = n(),
        .groups = "drop"
      ) %>%
      mutate(label = paste0(as.character(!!group_quo), " (n=", n, ")"))
    
    if (is.null(col)) {
      p <- ggplot(tab, aes(x = !!group_quo, y = m))
    } else {
      group_name <- as_name(group_quo)
      group_levels <- if (is.factor(tab[[group_name]])) {
        levels(droplevels(tab[[group_name]]))
      } else {
        sort(unique(as.character(tab[[group_name]])))
      }
      pal <- trial_palette(col, group_levels, group_name, col_spread = col_spread)
      
      tab <- tab %>%
        mutate(.plot_col = as.character(!!group_quo))
      
      p <- ggplot(tab, aes(x = !!group_quo, y = m, color = .data[[".plot_col"]])) +
        scale_color_manual(values = pal, guide = "none")
    }
    
    if (lines) {
      p <- p +
        geom_line(aes(group = 1), linewidth = lw)
    }

    p <- p +
      geom_pointrange(aes(
        ymin = m - 2 * se,
        ymax = m + 2 * se
      ), size=prs, linewidth=lw) +
      theme_poster() +
      labs(
        x = as_label(group_quo),
        y = as_label(enquo(var))
      )
    
    if (!has_facet) {
      p <- p +
        scale_x_discrete(labels = setNames(tab$label, tab[[as_name(group_quo)]]))
    }

    add_facets(p)

  } else {
    g1_name <- as_name(group_quo)
    g2_name <- as_name(group_color_quo)
    summary_groups <- c(list(group_quo, group_color_quo), facet_groups)
    
    tab <- data %>%
      group_by(!!!summary_groups) %>%
      summarise(
        m  = mean({{ var }}, na.rm = TRUE),
        sd = sd({{ var }}, na.rm = TRUE),
        se = sd / sqrt(n()),
        n  = n(),
        .groups = "drop"
      ) %>%
      mutate(cell = interaction(!!group_quo, !!group_color_quo, sep = " × ", drop = TRUE))
    
    lab_df <- data %>%
      count(!!group_quo, !!group_color_quo, name = "n") %>%
      mutate(
        cell = interaction(!!group_quo, !!group_color_quo, sep = " × ", drop = TRUE),
        label = paste0(.data[[g1_name]], " × ", .data[[g2_name]], " (n=", n, ")")
      )
    
    g1_levels <- lab_df %>%
      distinct(!!group_quo) %>%
      pull(!!group_quo) %>%
      as.character()
    
    g2_levels <- lab_df %>%
      distinct(!!group_color_quo) %>%
      pull(!!group_color_quo) %>%
      as.character()
    
    # one color per color-group level, repeated across first-group levels
    pal <- trial_palette(col, g2_levels, g2_name, col_spread = col_spread)

    legend_title_text <- if (is.null(legend_title)) {
      if (legend_by == "group_color") {
        as_label(group_color_quo)
      } else {
        paste(as_label(group_quo), "×", as_label(group_color_quo))
      }
    } else {
      legend_title
    }
    
    if (legend_by == "group_color") {
      tab <- tab %>%
        mutate(.plot_col = as.character(!!group_color_quo))

      color_lab_df <- data %>%
        count(!!group_color_quo, name = "n") %>%
        mutate(label = paste0(.data[[g2_name]], " (n=", n, ")"))

      color_breaks <- g2_levels[g2_levels %in% unique(tab$.plot_col)]
      color_labels <- setNames(color_lab_df$label, as.character(color_lab_df[[g2_name]]))
      color_labels <- apply_legend_labels(color_labels[color_breaks], color_breaks)

      if (lines) {
        tab <- tab %>%
          mutate(
            .plot_x = match(as.character(!!group_quo), g1_levels) +
              (match(as.character(!!group_color_quo), g2_levels) -
                 (length(g2_levels) + 1) / 2) * 0.3 / length(g2_levels),
            .line_group = as.character(!!group_quo)
          )
        p <- ggplot(tab, aes(
          x = .data[[".plot_x"]],
          y = m,
          color = .data[[".plot_col"]],
          group = .data[[".line_group"]]
        )) +
          geom_line(linewidth = lw)
        point_position <- position_identity()
      } else {
        p <- ggplot(tab, aes(
          x = !!group_quo,
          y = m,
          color = .data[[".plot_col"]],
          group = cell
        ))
        point_position <- position_dodge(width = 0.3)
      }

      p <- p +
        geom_pointrange(
          aes(
            ymin = m - 2 * se,
            ymax = m + 2 * se
          ),
          position = point_position,
          size=prs, linewidth=lw
        ) +
        scale_color_manual(
          values = pal[color_breaks],
          breaks = color_breaks,
          labels = color_labels
        )
    } else {
      cell_order <- unlist(lapply(g2_levels, function(g2) {
        paste(g1_levels, g2, sep = " × ")
      }))

      values <- setNames(
        unlist(lapply(g2_levels, function(g2) rep(pal[[g2]], length(g1_levels)))),
        cell_order
      )

      label_lookup <- lab_df %>%
        distinct(cell, label)
      labels_vec <- setNames(label_lookup$label, as.character(label_lookup$cell))
      cell_breaks <- cell_order[cell_order %in% unique(as.character(tab$cell))]
      labels_vec <- apply_legend_labels(labels_vec[cell_breaks], cell_breaks)

      if (lines) {
        tab <- tab %>%
          mutate(
            .plot_x = match(as.character(!!group_quo), g1_levels) +
              (match(as.character(!!group_color_quo), g2_levels) -
                 (length(g2_levels) + 1) / 2) * 0.3 / length(g2_levels),
            .line_group = as.character(!!group_quo)
          )
        p <- ggplot(tab, aes(
          x = .data[[".plot_x"]],
          y = m,
          color = cell,
          group = .data[[".line_group"]]
        )) +
          geom_line(linewidth = lw)
        point_position <- position_identity()
      } else {
        p <- ggplot(tab, aes(x = !!group_quo, y = m, color = cell, group = cell))
        point_position <- position_dodge(width = 0.3)
      }

      p <- p +
        geom_pointrange(
          aes(
            ymin = m - 2 * se,
            ymax = m + 2 * se
          ),
          position = point_position,
          size=prs, linewidth=lw
        ) +
        scale_color_manual(
          values = values,
          breaks = cell_breaks,
          labels = labels_vec
        )
    }
    
    if (lines) {
      p <- p +
        scale_x_continuous(
          breaks = seq_along(g1_levels),
          labels = g1_levels
        )
    }

    p <- p +
      theme_poster() +
      labs(
        x = as_label(group_quo),
        y = as_label(enquo(var)),
        color = legend_title_text
      )

    add_facets(p)
  }
}

distance_plot <- function(tx, ...) {
  if (!exists("px2deg", mode = "function")) {
    stop("px2deg() not found. Source functions/calc_func.R first.", call. = FALSE)
  }

  if (!"meanDistDeg" %in% names(tx)) {
    if (!"meanDistPx" %in% names(tx)) {
      stop("`tx` must contain `meanDistDeg` or `meanDistPx`.", call. = FALSE)
    }

    tx <- tx %>%
      mutate(meanDistDeg = px2deg(.data[["meanDistPx"]]))
  }

  required_cols <- c("monkey", "meanDistDeg", "distFixPeak", "distFixMid", "distPerm")
  missing_cols <- setdiff(required_cols, names(tx))

  if (length(missing_cols) > 0) {
    stop(
      paste0("Missing required columns: ", paste(missing_cols, collapse = ", ")),
      call. = FALSE
    )
  }

  tx_long <- tx %>%
    mutate(
      distFixPeakDeg = px2deg(.data[["distFixPeak"]]),
      distFixMidDeg = px2deg(.data[["distFixMid"]]),
      distPermDeg = px2deg(.data[["distPerm"]])
    ) %>%
    pivot_longer(
      cols = c(meanDistDeg, distFixPeakDeg, distFixMidDeg, distPermDeg),
      names_to = "distance_type",
      values_to = "distance"
    )

  trial_args <- rlang::enquos(...)
  trial_arg_names <- names(trial_args)

  has_trial_arg <- function(arg) {
    any(trial_arg_names == arg)
  }

  if (!has_trial_arg("legend_by")) {
    trial_args$legend_by <- "group_color"
  }

  if (!has_trial_arg("legend_title")) {
    trial_args$legend_title <- "Distance"
  }

  if (!has_trial_arg("legend_labels")) {
    trial_args$legend_labels <- c(
      meanDistDeg = "Mean distance",
      distFixPeakDeg = "Fix peak",
      distFixMidDeg = "Fix mid",
      distPermDeg = "Permutation"
    )
  }

  rlang::inject(
    trial_plot(tx_long, distance, monkey, distance_type, !!!trial_args)
  )
}

pool_plot <- function(summary_data, var, group, group2 = NULL, keep_fct_labels = FALSE,
                      col = NULL, col_spread = 0.75,
                      legend_title = NULL, legend_labels = NULL,
                      legend_by = c("interaction", "group_color"),
                      lines = FALSE,
                      legend = c("detailed", "simple"),
                      group_spacing = 0.7) {
  group_quo <- rlang::enquo(group)
  group2_quo <- rlang::enquo(group2)
  var_name <- rlang::as_name(rlang::enquo(var))
  legend <- match.arg(legend)
  legend_by <- if (legend == "simple") {
    "group_color"
  } else {
    match.arg(legend_by)
  }
  if (!is.logical(lines) || length(lines) != 1L || is.na(lines)) {
    stop("`lines` must be TRUE or FALSE.", call. = FALSE)
  }
  if (!is.numeric(group_spacing) || length(group_spacing) != 1L ||
      is.na(group_spacing) || group_spacing <= 0) {
    stop("`group_spacing` must be a positive number.", call. = FALSE)
  }
  
  tab0 <- dplyr::filter(summary_data, .data$variable == var_name)

  apply_legend_labels <- function(default_labels, breaks) {
    if (is.null(legend_labels)) {
      return(default_labels)
    }

    label_names <- names(legend_labels)
    has_label_names <- !is.null(label_names) && any(nzchar(label_names))

    if (has_label_names) {
      missing_labels <- setdiff(breaks, label_names)

      if (length(missing_labels) > 0) {
        stop(
          paste0(
            "`legend_labels` is missing labels for: ",
            paste(missing_labels, collapse = ", ")
          ),
          call. = FALSE
        )
      }

      stats::setNames(as.character(legend_labels[breaks]), breaks)
    } else {
      if (length(legend_labels) != length(breaks)) {
        stop(
          sprintf(
            "`legend_labels` must have %d values; got %d.",
            length(breaks),
            length(legend_labels)
          ),
          call. = FALSE
        )
      }

      stats::setNames(as.character(legend_labels), breaks)
    }
  }
  
  if (rlang::quo_is_null(group2_quo)) {
    tab <- tab0 %>%
      dplyr::mutate(label = paste0(as.character(!!group_quo), " (n=", .data$n, ")"))
    
    if (is.null(col)) {
      p <- ggplot2::ggplot(tab, ggplot2::aes(x = !!group_quo, y = .data$mean))
    } else {
      group_name <- rlang::as_name(group_quo)
      group_levels <- if (keep_fct_labels && is.factor(tab[[group_name]])) {
        levels(droplevels(tab[[group_name]]))
      } else {
        sort(unique(as.character(tab[[group_name]])))
      }
      pal <- trial_palette(col, group_levels, group_name, col_spread = col_spread)
      
      tab <- tab %>%
        dplyr::mutate(.plot_col = as.character(!!group_quo))
      
      p <- ggplot2::ggplot(tab, ggplot2::aes(x = !!group_quo, y = .data$mean, color = .data[[".plot_col"]])) +
        ggplot2::scale_color_manual(values = pal, guide = "none")
    }
    
    if (lines) {
      p <- p +
        ggplot2::geom_line(ggplot2::aes(group = 1), linewidth = lw)
    }

    p +
      ggplot2::geom_pointrange(
        ggplot2::aes(
          ymin = .data$mean - 2 * .data$se,
          ymax = .data$mean + 2 * .data$se
        ),
        size = prs, linewidth = lw
      ) +
      ggplot2::scale_x_discrete(labels = stats::setNames(tab$label, tab[[rlang::as_name(group_quo)]])) +
      theme_poster() +
      ggplot2::labs(
        x = rlang::as_label(group_quo),
        y = var_name
      )
  } else {
    g1_name <- rlang::as_name(group_quo)
    g2_name <- rlang::as_name(group2_quo)
    
    tab <- tab0 %>%
      dplyr::mutate(cell = interaction(!!group_quo, !!group2_quo, sep = " × ", drop = TRUE))
    
    lab_df <- tab %>%
      dplyr::mutate(
        cell = interaction(!!group_quo, !!group2_quo, sep = " × ", drop = TRUE),
        label = paste0(.data[[g1_name]], " × ", .data[[g2_name]], " (n=", .data$n, ")")
      )
    
    # g1_levels <- lab_df %>%
    #   dplyr::distinct(!!group_quo) %>%
    #   dplyr::pull(!!group_quo) %>%
    #   as.character()
    # 
    # g2_levels <- lab_df %>%
    #   dplyr::distinct(!!group2_quo) %>%
    #   dplyr::pull(!!group2_quo) %>%
    #   as.character()
    if (keep_fct_labels) {
      get_plot_levels <- function(x) {
        if (is.factor(x)) {
          levels(droplevels(x))
        } else {
          unique(as.character(x))
        }
      }
      
      g1_levels <- get_plot_levels(lab_df[[g1_name]])
      g2_levels <- get_plot_levels(lab_df[[g2_name]])
    } else {
      g1_levels <- sort(unique(as.character(lab_df[[g1_name]])))
      g2_levels <- sort(unique(as.character(lab_df[[g2_name]])))
    }
    
    pal <- trial_palette(col, g2_levels, g2_name, col_spread = col_spread)
    legend_title_text <- if (is.null(legend_title)) {
      if (legend_by == "group_color") {
        rlang::as_label(group2_quo)
      } else {
        paste(rlang::as_label(group_quo), "×", rlang::as_label(group2_quo))
      }
    } else {
      legend_title
    }

    if (legend_by == "group_color") {
      tab <- tab %>%
        dplyr::mutate(.plot_col = as.character(!!group2_quo))

      color_lab_df <- lab_df %>%
        dplyr::group_by(!!group2_quo) %>%
        dplyr::summarise(n = sum(.data$n), .groups = "drop") %>%
        dplyr::mutate(label = paste0(.data[[g2_name]], " (n=", .data$n, ")"))

      color_breaks <- g2_levels[g2_levels %in% unique(tab$.plot_col)]
      color_labels <- if (legend == "simple") {
        stats::setNames(color_breaks, color_breaks)
      } else {
        stats::setNames(color_lab_df$label, as.character(color_lab_df[[g2_name]]))
      }
      color_labels <- apply_legend_labels(color_labels[color_breaks], color_breaks)

      tab <- tab %>%
        dplyr::mutate(
          .plot_x = 1 +
            (match(as.character(!!group_quo), g1_levels) - 1) * group_spacing +
            (match(as.character(!!group2_quo), g2_levels) -
               (length(g2_levels) + 1) / 2) * 0.3 / length(g2_levels),
          .line_group = as.character(!!group_quo)
        )
      p <- ggplot2::ggplot(
        tab,
        ggplot2::aes(
          x = .data[[".plot_x"]],
          y = .data$mean,
          color = .data[[".plot_col"]],
          group = .data[[".line_group"]]
        )
      )
      if (lines) {
        p <- p + ggplot2::geom_line(linewidth = lw)
      }

      p <- p +
        ggplot2::geom_pointrange(
          ggplot2::aes(
            ymin = .data$mean - 2 * .data$se,
            ymax = .data$mean + 2 * .data$se
          ),
          position = ggplot2::position_identity(),
          size = prs, linewidth = lw
        ) +
        ggplot2::scale_color_manual(
          values = pal[color_breaks],
          breaks = color_breaks,
          labels = color_labels
        )
    } else {
      cell_order <- unlist(lapply(g2_levels, function(g2) {
        paste(g1_levels, g2, sep = " × ")
      }))

      values <- stats::setNames(
        unlist(lapply(g2_levels, function(g2) rep(pal[[g2]], length(g1_levels)))),
        cell_order
      )

      labels_vec <- stats::setNames(lab_df$label, as.character(lab_df$cell))
      cell_breaks <- cell_order[cell_order %in% unique(as.character(tab$cell))]
      labels_vec <- apply_legend_labels(labels_vec[cell_breaks], cell_breaks)

      tab <- tab %>%
        dplyr::mutate(
          .plot_x = 1 +
            (match(as.character(!!group_quo), g1_levels) - 1) * group_spacing +
            (match(as.character(!!group2_quo), g2_levels) -
               (length(g2_levels) + 1) / 2) * 0.3 / length(g2_levels),
          .line_group = as.character(!!group_quo)
        )
      p <- ggplot2::ggplot(
        tab,
        ggplot2::aes(
          x = .data[[".plot_x"]],
          y = .data$mean,
          color = .data$cell,
          group = .data[[".line_group"]]
        )
      )
      if (lines) {
        p <- p + ggplot2::geom_line(linewidth = lw)
      }

      p <- p +
        ggplot2::geom_pointrange(
          ggplot2::aes(
            ymin = .data$mean - 2 * .data$se,
            ymax = .data$mean + 2 * .data$se
          ),
          position = ggplot2::position_identity(),
          size = prs, linewidth = lw
        ) +
        ggplot2::scale_color_manual(
          values = values,
          breaks = cell_breaks,
          labels = labels_vec
        )
    }

    p <- p +
      ggplot2::scale_x_continuous(
        breaks = 1 + (seq_along(g1_levels) - 1) * group_spacing,
        labels = g1_levels
      )

    p +
      theme_poster() +
      ggplot2::labs(
        x = rlang::as_label(group_quo),
        y = var_name,
        color = legend_title_text
      )
  }
}
