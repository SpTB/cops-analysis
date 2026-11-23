weighted_var <- function(data, value_col, count_col) {
  if (!is.data.frame(data)) {
    stop("data must be a data.frame", call. = FALSE)
  }
  
  if (!is.character(value_col) || length(value_col) != 1L) {
    stop("value_col must be a single column name string", call. = FALSE)
  }
  if (!is.character(count_col) || length(count_col) != 1L) {
    stop("count_col must be a single column name string", call. = FALSE)
  }
  if (!(value_col %in% names(data))) {
    stop(sprintf("Column '%s' not found in data", value_col), call. = FALSE)
  }
  if (!(count_col %in% names(data))) {
    stop(sprintf("Column '%s' not found in data", count_col), call. = FALSE)
  }
  
  out <- data
  out$.value <- as.numeric(out[[value_col]])
  out$.count <- as.numeric(out[[count_col]])
  out$.weighted_value <- out$.value * out$.count
  rownames(out) <- NULL
  out
}


bootstrap_func <- function(data, value_col, count_col, n_boot = 2000, seed = NULL) {
  weighted_data <- weighted_var(data, value_col, count_col)
  weighted_data <- weighted_data[
    is.finite(weighted_data$.value) &
      is.finite(weighted_data$.count) &
      weighted_data$.count > 0,
    ,
    drop = FALSE
  ]
  
  if (nrow(weighted_data) == 0L) {
    return(data.frame(
      n = 0L,
      mean = NA_real_,
      se = NA_real_
    ))
  }
  
  if (!is.null(seed)) {
    set.seed(seed)
  }
  
  weighted_mean_once <- function(df) {
    sum(df$.weighted_value, na.rm = TRUE) / sum(df$.count, na.rm = TRUE)
  }
  
  boot_vals <- replicate(n_boot, {
    idx <- sample.int(nrow(weighted_data), size = nrow(weighted_data), replace = TRUE)
    weighted_mean_once(weighted_data[idx, , drop = FALSE])
  })
  
  data.frame(
    n = nrow(weighted_data),
    mean = weighted_mean_once(weighted_data),
    se = stats::sd(boot_vals)
  )
}


bootstrap_family <- function(data, value_prefix, count_prefix = "nTrackedSamples",
                             n_boot = 2000, seed = NULL) {
  if (!is.data.frame(data)) {
    stop("data must be a data.frame", call. = FALSE)
  }
  if (!is.character(value_prefix) || length(value_prefix) != 1L) {
    stop("value_prefix must be a single string", call. = FALSE)
  }
  if (!is.character(count_prefix) || length(count_prefix) != 1L) {
    stop("count_prefix must be a single string", call. = FALSE)
  }
  
  value_cols <- names(data)[startsWith(names(data), value_prefix)]
  if (length(value_cols) == 0L) {
    stop(sprintf("No columns found starting with '%s'", value_prefix), call. = FALSE)
  }
  
  if (is.null(seed)) {
    seeds <- rep(list(NULL), length(value_cols))
  } else {
    seeds <- as.list(seed + seq_along(value_cols) - 1L)
  }
  
  pieces <- vector("list", length(value_cols))
  for (i in seq_along(value_cols)) {
    value_col <- value_cols[[i]]
    suffix <- sub(paste0("^", value_prefix), "", value_col)
    
    if (identical(suffix, "")) {
      count_col <- count_prefix
    } else {
      count_col <- paste0(count_prefix, suffix)
    }
    
    if (!(count_col %in% names(data))) {
      warning(sprintf("Skipping '%s': count column '%s' not found", value_col, count_col), call. = FALSE)
      next
    }
    
    stats_df <- bootstrap_func(
      data,
      value_col = value_col,
      count_col = count_col,
      n_boot = n_boot,
      seed = seeds[[i]]
    )
    stats_df$variable <- value_col
    stats_df$count_col <- count_col
    pieces[[i]] <- stats_df[, c("variable", "count_col", "n", "mean", "se")]
  }
  
  pieces <- Filter(Negate(is.null), pieces)
  if (length(pieces) == 0L) {
    return(data.frame(
      variable = character(),
      count_col = character(),
      n = integer(),
      mean = numeric(),
      se = numeric()
    ))
  }
  
  out <- do.call(rbind, pieces)
  rownames(out) <- NULL
  out
}


bootstrap_family_grouped <- function(data, value_prefix, group_cols,
                                     count_prefix = "nTrackedSamples",
                                     n_boot = 2000, seed = NULL) {
  if (!is.data.frame(data)) {
    stop("data must be a data.frame", call. = FALSE)
  }
  if (!is.character(group_cols) || length(group_cols) < 1L) {
    stop("group_cols must be a non-empty character vector", call. = FALSE)
  }
  missing_cols <- setdiff(group_cols, names(data))
  if (length(missing_cols) > 0L) {
    stop(sprintf(
      "Grouping columns not found in data: %s",
      paste(missing_cols, collapse = ", ")
    ), call. = FALSE)
  }
  
  group_df <- unique(data[group_cols])
  pieces <- vector("list", nrow(group_df))
  
  for (i in seq_len(nrow(group_df))) {
    mask <- rep(TRUE, nrow(data))
    for (col in group_cols) {
      mask <- mask & (data[[col]] == group_df[[col]][i])
    }
    subset_data <- data[mask, , drop = FALSE]
    stats_df <- bootstrap_family(
      subset_data,
      value_prefix = value_prefix,
      count_prefix = count_prefix,
      n_boot = n_boot,
      seed = if (is.null(seed)) NULL else seed + i - 1L
    )
    for (col in group_cols) {
      stats_df[[col]] <- group_df[[col]][i]
    }
    pieces[[i]] <- stats_df[, c(group_cols, "variable", "count_col", "n", "mean", "se")]
  }
  
  out <- do.call(rbind, pieces)
  rownames(out) <- NULL
  out
}


bootstrap_grouped <- function(data, value_col, count_col, group_cols,
                              n_boot = 2000, seed = NULL) {
  if (!is.data.frame(data)) {
    stop("data must be a data.frame", call. = FALSE)
  }
  if (!is.character(value_col) || length(value_col) != 1L) {
    stop("value_col must be a single string", call. = FALSE)
  }
  if (!is.character(count_col) || length(count_col) != 1L) {
    stop("count_col must be a single string", call. = FALSE)
  }
  if (!is.character(group_cols) || length(group_cols) < 1L) {
    stop("group_cols must be a non-empty character vector", call. = FALSE)
  }
  
  needed <- c(value_col, count_col, group_cols)
  missing_cols <- setdiff(needed, names(data))
  if (length(missing_cols) > 0L) {
    stop(sprintf(
      "Columns not found in data: %s",
      paste(missing_cols, collapse = ", ")
    ), call. = FALSE)
  }
  
  group_df <- unique(data[group_cols])
  pieces <- vector("list", nrow(group_df))
  
  for (i in seq_len(nrow(group_df))) {
    mask <- rep(TRUE, nrow(data))
    for (col in group_cols) {
      mask <- mask & (data[[col]] == group_df[[col]][i])
    }
    subset_data <- data[mask, , drop = FALSE]
    stats_df <- bootstrap_func(
      subset_data,
      value_col = value_col,
      count_col = count_col,
      n_boot = n_boot,
      seed = if (is.null(seed)) NULL else seed + i - 1L
    )
    stats_df$variable <- value_col
    stats_df$count_col <- count_col
    for (col in group_cols) {
      stats_df[[col]] <- group_df[[col]][i]
    }
    pieces[[i]] <- stats_df[, c(group_cols, "variable", "count_col", "n", "mean", "se")]
  }
  
  out <- do.call(rbind, pieces)
  rownames(out) <- NULL
  out
}

pivot_dist_bootstrap_time <- function(data, base_var, group_cols,
                                 count_base = "nTrackedSamples",
                                 n_boot = 2000, seed = NULL) {
  base_name <- rlang::as_name(rlang::enquo(base_var))
  
  long_data <- dplyr::bind_rows(
    data %>%
      dplyr::mutate(
        tracked_dist_name = "early",
        !!base_name := .data[[paste0(base_name, "Early")]],
        !!count_base := .data[[paste0(count_base, "Early")]]
      ),
    data %>%
      dplyr::mutate(
        tracked_dist_name = "late",
        !!base_name := .data[[paste0(base_name, "Late")]],
        !!count_base := .data[[paste0(count_base, "Late")]]
      )
  )
  
  bootstrap_grouped(
    long_data,
    value_col = base_name,
    count_col = count_base,
    group_cols = c(group_cols, "tracked_dist_name"),
    n_boot = n_boot,
    seed = seed
  )
}

pivot_dist_bootstrap_dist <- function(data, base_var, group_cols,
                                      count_base = "nTrackedSamples",
                                      n_boot = 2000, seed = NULL) {
  base_name <- rlang::as_name(rlang::enquo(base_var))
  value_cols <- setNames(
    vapply(
      c("Far", "Mid", "Near"),
      function(distance) {
        old_name <- paste0(base_name, distance)
        new_name <- sub("(Deg|Px)$", paste0(distance, "\\1"), base_name)
        candidates <- unique(c(old_name, new_name))
        match <- candidates[candidates %in% names(data)]

        if (length(match) == 0L) {
          stop(sprintf(
            "Distance column not found for '%s' and '%s' (tried: %s)",
            base_name, tolower(distance), paste(candidates, collapse = ", ")
          ), call. = FALSE)
        }

        match[[1L]]
      },
      character(1)
    ),
    c("Far", "Mid", "Near")
  )
  
  long_data <- dplyr::bind_rows(
    data %>%
      dplyr::mutate(
        tracked_dist_name = "far",
        !!base_name := .data[[value_cols[["Far"]]]],
        !!count_base := .data[[paste0(count_base, "Far")]]
      ),
    data %>%
      dplyr::mutate(
        tracked_dist_name = "mid",
        !!base_name := .data[[value_cols[["Mid"]]]],
        !!count_base := .data[[paste0(count_base, "Mid")]]
      ),
    data %>%
      dplyr::mutate(
        tracked_dist_name = "near",
        !!base_name := .data[[value_cols[["Near"]]]],
        !!count_base := .data[[paste0(count_base, "Near")]]
      )
  )
  
  bootstrap_grouped(
    long_data,
    value_col = base_name,
    count_col = count_base,
    group_cols = c(group_cols, "tracked_dist_name"),
    n_boot = n_boot,
    seed = seed
  )
}

# Backward-compatible name used by the analysis scripts.
pivot_dist_bootstrap <- pivot_dist_bootstrap_dist
