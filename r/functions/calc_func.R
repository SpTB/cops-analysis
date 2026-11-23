px2deg <- function(px, dist_cm=58,
                   monitor_width_cm = 38.5,
                   screen_width_px = 1920) {
 
  dpp <- atan((monitor_width_cm / 2) /dist_cm) * 180 / pi /
    (screen_width_px / 2)
  px * dpp
}