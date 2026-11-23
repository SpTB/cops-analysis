source("setup.R")

# aggregating modelling results (SM/SM3 model)

library(purrr)
library(readr)
library(tidyverse)
source(file.path(cops_r_root, "functions/plot_func.R"))
source(file.path(cops_r_root, "functions/summary_func.R"))
source(file.path(cops_r_root, "functions/bootstrap_func.R"))
source(file.path(cops_r_root, "functions/calc_func.R"))
source(file.path(cops_r_root, "functions/load_func.R"))

datadir = cops_model_output_root()
models=c('tidSM', 'tidSM3')

# pups: for analysing tracking episodes
sm_pup_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'pupil', full.names = T)
sm3_pup_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'pupil', full.names = T)

#extract preds
outP <- map_dfr(
  sm3_pup_files,
  ~ read_csv(.x, show_col_types = FALSE)
)


### PUPILS
pdat <- outP |>
  mutate(
    day_id = interaction(monkey, date, drop = TRUE),
    block_id = interaction(monkey, date, block, drop = TRUE),
    trial_id = interaction(
      monkey, date, block, originalTrialNo,
      drop = TRUE
    ),
    trackedDist = meanTrackedTargetRewardDistDeg,
    otherDist = 2 * distM - trackedDist,
  ) |>
  group_by(block_id) |>
  mutate(
    trackD_block_mean =
      mean(trackedDist, na.rm = TRUE),
    trackD_within =
      trackedDist - trackD_block_mean,
    
    untrackD_block_mean =
      mean(otherDist, na.rm = TRUE),
    untrackD_within =
      otherDist - untrackD_block_mean,
    
    radial_block_mean =
      mean(meanGazeRadialErrorDeg, na.rm = TRUE),
    radial_within =
      meanGazeRadialErrorDeg - radial_block_mean,
    
    duration_block_mean =
      mean(episodeDurationSec, na.rm = TRUE),
    duration_within =
      episodeDurationSec - duration_block_mean,
    # 
    # time_within_mean =
    #   mean(chunkTimeWithinTrialSec, na.rm = TRUE),
    # time_within =
    #   chunkTimeWithinTrialSec - time_within_mean,
  ) |>
  ungroup() |>
  group_by(day_id) |>
  mutate(
    trial_progress = {
      trial_min <- min(trial, na.rm = TRUE)
      trial_span <- max(trial, na.rm = TRUE) - trial_min
      
      if (is.finite(trial_span) && trial_span > 0) {
        (trial - trial_min) / trial_span
      } else {
        rep(0, n())
      }
    }
  ) |>
  ungroup()

pdat$trackD_withinz=scale(pdat$trackD_within)
pdat$untrackD_withinz=scale(pdat$untrackD_within)

pdat$radial_withinz=scale(pdat$radial_within)
pdat$duration_within=scale(pdat$duration_within)
pdat$coh=scale(pdat$targetVisibility)
pdat$trial_progress=scale(pdat$trial_progress)
#pdat$time_within = scale(pdat$time_within)
pdat$meanPupilz = scale(pdat$meanPupilRaw)

pm1 <- lmerTest::lmer(
  data = pdat %>% filter(monkey=='kaki'),
  meanPupilz ~ trackD_withinz +untrackD_withinz +radial_withinz +
    duration_within +
    trackD_block_mean +untrackD_block_mean +radial_block_mean +
    duration_block_mean +
    coh +
    trial_progress + #time_within+
    (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
#VarCorr((pm1xx))
summary(pm1)

pm2 <- lmerTest::lmer(
  data = pdat %>% filter(monkey=='lychee'),
  meanPupilz ~ trackD_withinz +untrackD_withinz +radial_withinz +
    duration_within +
    trackD_block_mean +untrackD_block_mean +radial_block_mean +
    duration_block_mean +
    coh +
    trial_progress + #time_within+
    (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
VarCorr((pm2))
summary(pm2)




#params
library(sjPlot)

term_order <- c(
  "trackD_withinz",
  "untrackD_withinz",
#  "radial_within",
  "coh",
  "duration_within",
  "trial_progress"
)

sjPlot::plot_model(
  pm1,
  type = "est",
  title='',
  terms=term_order,
  show.values = TRUE,
  transform = NULL,
  show.p = TRUE,
  value.size = 6,
  dot.size = 4,#ps+2.5,    # point size
  digits = 4,
  line.size = 2,#ps  # CI line thickness
) + theme_classic() + 
  geom_hline(yintercept = 0, linetype='dashed')+
  scale_x_discrete(limits = rev(term_order),
                   labels=rev(c('Tr->R', 'Un->R', #'gazeBias', 
                                'coh', 'duration', 'time session')))+
  #coord_cartesian(xlim=c(-.5, .5))+
  theme(
    axis.text = element_text(size=ts),
    axis.title = element_text(size = ts)
  )+ylim(c(-.15, .15))


pmx <- lmerTest::lmer(
  data = pdat %>% filter(monkey=='kaki'),
  meanPupilz ~ trackD_within +untrackD_within +radial_withinz +
    duration_within +
    trackD_block_mean +untrackD_block_mean +radial_block_mean +
    duration_block_mean +
    coh +
    trial_progress + #time_within+
    (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)

predt1 <- ggpredict(
  pmx,
  terms = c(
    "trackD_within [-10,0,5]"
  )
) 

predu1 <- ggpredict(
  pmx,
  terms = c(
    "untrackD_within [-10,0,5]"
  )
) 

p1 <- as.data.frame(predt1) %>%
  mutate(condition = "Tracked")

p2 <- as.data.frame(predu1) %>%
  mutate(condition = "Untracked")

# Combine
preds <- bind_rows(p1, p2)

# Plot
ggplot(
  preds,
  aes(
    x = x,
    y = predicted,
    color = condition,
    fill = condition
  )
) +
  geom_ribbon(
    aes(ymin = conf.low, ymax = conf.high),
    alpha = .2,
    color = NA
  ) +
  geom_line(linewidth = 1) +
  scale_x_continuous(
    labels = function(x) round(x + mean(pdat$trackedDist))
  ) +
  # geom_hline(
  #   yintercept = 0,
  #   linetype = "dashed"
  # ) +
  labs(
    x = "Distance (deg)",
    y = "Predicted Tracking Bias (deg)",
    color = NULL,
    fill = NULL
  ) +
  theme_classic(base_size=15)








#bayesian
library(brms)

form <- bf(
  meanPupilZ ~
    target_within +
    radial_within +
    duration_within +
    targetVisibility +
    trial_progress +
  #  (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)

priors <- c(
  prior(normal(0, 0.5), class = "Intercept"),
  
  # Pupil SD change per degree
  prior(normal(0, 0.10), class = "b", coef = "target_within"),
  prior(normal(0, 0.10), class = "b", coef = "radial_within"),
  
  # Pupil SD change per second
  prior(normal(0, 0.20), class = "b", coef = "duration_within"),
  
  # Default prior for remaining fixed effects
  prior(normal(0, 0.5), class = "b"),
  
  prior(exponential(2), class = "sd"),
  prior(exponential(1), class = "sigma")
)


pm_bayes_ka <- brm(
  formula = form,
  data = pdat %>% filter(monkey=='kaki'),
  family = student(), #gaussian
  prior = priors,
  chains = 4,
  cores = 4,
  iter = 4000,
  warmup = 2000,
  control = list(
    adapt_delta = 0.95,
    max_treedepth = 12
  ),
  seed = 123
)

summary(pm_bayes_ka)
plot(pm_bayes_ka)
pp_check(pm_bayes_ka)

hypothesis(pm_bayes_ka, "target_within > 0")
hypothesis(pm_bayes_ka, "radial_within > 0")
hypothesis(pm_bayes_ka, "duration_within > 0")
# what about raw gaze?

# pm1x = lmerTest::lmer(
#   data=outP %>% filter(monkey=='ka'),
#   meanPupilZ ~z_gazeDist + z_duration + z_coh + z_trialDay +
#     (1 | block_id),
# )
# summary(pm1x)
# 
# pm2x = lmerTest::lmer(
#   data=outP %>% filter(monkey=='ly'),
#   meanPupilZ ~z_gazeDist + z_duration + z_coh + z_trialDay +
#     (1 | block_id),
# )
# summary(pm2x)