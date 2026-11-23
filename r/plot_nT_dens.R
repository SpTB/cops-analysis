source("setup.R")

library(ggplot2)

# SM3 distance-gated non-tracking parameters
exclusion_radius_deg <- 4.0  # midpoint of transition
transition_width_deg <- 0.5  # smaller = sharper transition
near_target_floor    <- 0.02 # minimum relative density near a target

distance_deg <- seq(0, 15, length.out = 1000)

# Relative, unnormalized non-tracking density
nontracking_gate <- near_target_floor +
  (1 - near_target_floor) *
  plogis(
    (distance_deg - exclusion_radius_deg) /
      transition_width_deg
  )

plot_data <- data.frame(
  distance_deg = distance_deg,
  relative_density = nontracking_gate
)

ggplot(plot_data, aes(distance_deg, relative_density)) +
  geom_line(linewidth = 1.2, color = "#7B3294") +
  geom_vline(
    xintercept = exclusion_radius_deg,
    linetype = "dashed",
    color = "gray35"
  ) +
  annotate(
    "text",
    x = exclusion_radius_deg,
    y = 1,
    label = "exclusion radius",
    hjust = -0.05,
    vjust = 1.4
  ) +
  coord_cartesian(ylim = c(0, 1.02), xlim=c(0,8)) +
  labs(
    x = "Distance from nearest target (deg)",
    y = "Relative non-tracking density",
    title = "Distance-gated SM3 non-tracking emission"
  ) +
  theme_classic(base_size = 20)