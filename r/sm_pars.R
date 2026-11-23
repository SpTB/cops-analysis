source("setup.R")


#params (SM3):
datadir = cops_model_output_root()
models=c('tidSM', 'tidSM3')
ka=read_csv(paste0(datadir, '/',models[2],'/fits/params/kaki_sm3_fitted_parameters.csv'))
ly=read_csv(paste0(datadir, '/',models[2],'/fits/params/lychee_sm3_fitted_parameters.csv'))

#clean
vis_lvls=c(.6,.7,.8,.9,1)
ka=ka %>% filter(targetVisibility %in% vis_lvls)
ly=ly %>% filter(targetVisibility %in% vis_lvls)

dat <- bind_rows(
  ka %>% mutate(monkey = "ka"),
  ly %>% mutate(monkey = "ly")
)


#1-per-session
ka$sensorimotor_latency_ms[!is.na(ka$sensorimotor_latency_ms)]
ly$sensorimotor_latency_ms[!is.na(ly$sensorimotor_latency_ms)]

ka$sigma_motor[!is.na(ka$sigma_motor)]
ly$sigma_motor[!is.na(ly$sigma_motor)]



#plot...
t.test(ka$sigma_motor[!is.na(ka$sigma_motor)], ly$sigma_motor[!is.na(ly$sigma_motor)]
)

ka$beta_velocity[!is.na(ka$beta_velocity)]
ly$beta_velocity[!is.na(ly$beta_velocity)]

### sensory intercept

# ka %>% group_by(condition, block) %>% summarise(mean(sensory_sd_typical_speed))
# ly %>% group_by(condition, block) %>% summarise(mean(sensory_sd_typical_speed))

ka %>% group_by(condition) %>% summarise(mean(sensory_sd_typical_speed))
ly %>% group_by(condition) %>% summarise(mean(sensory_sd_typical_speed))

ps=1.7
ts=24
pd=position_dodge(width=.05)
ggplot(
  dat,
  aes(
    x = targetVisibility,
    y = sensory_sd_typical_speed,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "sensory uncertainty (deg)",
    x = "coherence"
  ) +
  coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )


## by block
ka %>% group_by(block) %>% summarise(mean(sensory_sd_typical_speed))
ly %>% group_by(block) %>% summarise(mean(sensory_sd_typical_speed))

ggplot(
  dat %>% filter(block<4),
  aes(
    x = as.factor(block),
    y = sensory_sd_typical_speed,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "sensory uncertainty (deg)",
    x = "block number"
  ) +
  coord_cartesian(ylim = c(1, 4)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )



### p_switch (given tracking)
ka$switch_rate_per_s = -30 * log(1 - ka$p_switch)
ka$mean_dwell_s      <- 1 / ka$switch_rate_per_s
ly$switch_rate_per_s = -30 * log(1 - ly$p_switch)
ly$mean_dwell_s      <- 1 / ly$switch_rate_per_s
dat$switch_rate_per_s = -30 * log(1 - dat$p_switch)
dat$mean_dwell_s      <- 1 / dat$switch_rate_per_s

ggplot(
  dat,
  aes(
    x = targetVisibility,
    y = switch_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "switch rate (1/s)",
    x = "coherence"
  ) +
 # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

##by block
ggplot(
  dat %>% filter(block<4),
  aes(
    x = as.factor(block),
    y =switch_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "switch rate (1/s)",
    x = "block number"
  ) +
  # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

ka %>% group_by(condition) %>% summarise(mean(mean_dwell_s)) # per second 
ly  %>% group_by(condition) %>% summarise(mean(mean_dwell_s)) # per second 

ka %>% group_by(block) %>% summarise(mean(mean_dwell_s))
ly %>% group_by(block) %>% summarise(mean(mean_dwell_s))

### acq time

ggplot(
  dat,
  aes(
    x = targetVisibility,
    y = acquisition_rate_per_s,#switch_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "acquisition rate (1/s)",
    x = "coherence"
  ) +
  # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

##by block
ggplot(
  dat %>% filter(block<4),
  aes(
    x = as.factor(block),
    y = acquisition_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "acquisition rate (1/s)",
    x = "block number"
  ) +
  # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

ka %>% group_by(condition) %>% summarise(1/mean(acquisition_rate_per_s))
ly %>% group_by(condition) %>% summarise(1/mean(acquisition_rate_per_s, na.rm=T)) 

ka %>% group_by(block) %>% summarise(mean(acquisition_rate_per_s))
ly %>% group_by(block) %>% summarise(mean(acquisition_rate_per_s, na.rm=T)) 

### loss rate
ggplot(
  dat,
  aes(
    x = targetVisibility,
    y = loss_rate_per_s,#switch_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "loss rate (1/s)",
    x = "coherence"
  ) +
  # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

##by block
ggplot(
  dat %>% filter(block<4),
  aes(
    x = as.factor(block),
    y = loss_rate_per_s,
    color = monkey
  )
) +
  stat_summary(
    fun = mean,
    geom = "line",
    aes(group = monkey),
    linewidth = ps,
    position = pd,
  ) +
  stat_summary(
    fun = mean,
    fun.min = \(x) mean(x, na.rm = TRUE) -
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    fun.max = \(x) mean(x, na.rm = TRUE) +
      sd(x, na.rm = TRUE) / sqrt(sum(!is.na(x))),
    geom = "pointrange",
    position = pd,
    size = ps,
    linewidth = ps
  ) +
  scale_color_manual(
    values = c(
      "ka" = "steelblue",
      "ly" = "darkorange"
    )
  ) +
  theme_classic() +
  labs(
    y = "loss rate (1/s)",
    x = "block number"
  ) +
  # coord_cartesian(ylim = c(1, 6.5)) +
  theme(
    axis.text = element_text(size = ts),
    axis.title = element_text(size = ts),
    legend.position = "none"
  )

ka %>% group_by(condition) %>% summarise(1/mean(loss_rate_per_s))
ly %>% group_by(condition) %>% summarise(1/mean(loss_rate_per_s)) 

ka %>% group_by(block) %>% summarise(1/mean(loss_rate_per_s))
ly %>% group_by(block) %>% summarise(1/mean(loss_rate_per_s))

