pivot_dist_col <- function(data, base_name, distance) {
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
}

pivot_dist <- function(data, base_var) {
  base_name <- as_name(enquo(base_var))

  cols <- vapply(
    c("Far", "Mid", "Near"),
    function(distance) pivot_dist_col(data, base_name, distance),
    character(1)
  )
  
  data %>%
    pivot_longer(
      cols = all_of(cols),
      names_to = "tracked_dist_name",
      values_to = "tracked_dist_val"
    ) %>%
    mutate(
      tracked_dist_name = recode(tracked_dist_name,
                                 !!cols[1] := "far",
                                 !!cols[2] := "mid",
                                 !!cols[3] := "near"
      )
    )
}

pivot_dist2 <- function(data, base_var, count_base = "nTrackedSamples") {
  base_name <- rlang::as_name(rlang::enquo(base_var))
  value_cols <- setNames(
    vapply(
      c("Far", "Mid", "Near"),
      function(distance) pivot_dist_col(data, base_name, distance),
      character(1)
    ),
    c("Far", "Mid", "Near")
  )
  
  dplyr::bind_rows(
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
}
