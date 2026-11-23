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
# trials: as processed by processCoPsEye
sm_trial_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'trials', full.names = T)
sm3_trial_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'trials', full.names = T)

# chunks: for analysing tracking episodes
sm_chunk_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'chunk', full.names = T)
sm3_chunk_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'chunk', full.names = T)

# pups: for analysing tracking episodes
sm_pup_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'pupil', full.names = T)
sm3_pup_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'pupil', full.names = T)

#extract preds
outT <- map_dfr(
  sm3_trial_files,
  ~ read_csv(.x, show_col_types = FALSE)
)

outC <- map_dfr(sm3_chunk_files,
                ~ read_csv(.x, show_col_types = FALSE)
)

outP <- map_dfr(
  sm3_pup_files,
  ~ read_csv(.x, show_col_types = FALSE)
)



### SELECTION (CHUNKS)
outC$trial=as.numeric(as.character(outC$trial))
cdat = outC %>% 
  mutate(
    day_id = interaction(monkey, date, drop = TRUE),
    block_id = interaction(monkey, date, block, drop = TRUE),
    trial_id = interaction(
      monkey, date, block, originalTrialNo,
      drop = TRUE),
    # distM=scale(meanRewardDistCloserDeg + meanRewardDistFartherDeg),
    # distD = scale(meanRewardDistanceGapDeg)
  )|>
  group_by(block_id) |>
  mutate(
    distM_block_mean =
      mean(distM_onset, na.rm = TRUE),
    distM_within =
      distM_onset - distM_block_mean,
    
    distD_block_mean =
      mean(distD_onset, na.rm = TRUE),
    distD_within =
      distD_onset - distD_block_mean,
    
    time_within_mean =
      mean(chunkTimeWithinTrialSec, na.rm = TRUE),
    time_within =
      chunkTimeWithinTrialSec - time_within_mean,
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
cdat$distM_within=scale(cdat$distM_within)
cdat$distD_within=scale(cdat$distD_within)
cdat$coh = scale(cdat$targetVisibility)
cdat$time_within = scale(cdat$time_within)
cdat$trial_progress=scale(cdat$trial_progress)
# trial_lookup <- outC |>
#   distinct(monkey, date, block, originalTrialNo) |>
#   arrange(monkey, date, block, originalTrialNo) |>
#   group_by(monkey, date) |>
#   mutate(
#     trial_day = row_number(),
#     trial_progress = if (n() > 1) {
#       (trial_day - 1) / (n() - 1)
#     } else {
#       0
#     }
#   ) |>
#   ungroup()
# 
# cdatx <- cdat |>
#   left_join(
#     trial_lookup,
#     by = c("monkey", "date", "block", "originalTrialNo")
#   )


cm1 <- lme4::glmer(
  data = cdat %>% filter(monkey=='ka'),
  family='binomial',
  trackedCloser ~ distM_within * distD_within +#duration_within +
    distM_block_mean + distD_block_mean +#duration_block_mean +
    coh +
    trial_progress + time_within +
     (1 | day_id) +
    (1 | block_id) #+
#    (1 | trial_id)
)
VarCorr((cm1))
summary(cm1)

#params
library(sjPlot)

term_order <- c(
  "distD_within",
  "distM_within",
  "distM_within:distD_within",
  "coh",
  "trial_progress",
  "time_within"
)

sjPlot::plot_model(
  cm1,
  type = "est",
  title='',
  terms=term_order,
  show.values = TRUE,
  transform = NULL,
  show.p = TRUE,
  value.size = 6,
  dot.size = ps+2.5,    # point size
  line.size = ps  # CI line thickness
) + theme_classic() + 
  geom_hline(yintercept = 0, linetype='dashed')+
  scale_x_discrete(limits = rev(term_order),
                   labels=rev(c('distD', 'distM', 'distD:distM', 
                                'coh', 'time session', 'time trial')))+
  #coord_cartesian(xlim=c(-.5, .5))+
  theme(
    axis.text = element_text(size=ts),
    axis.title = element_text(size = ts)
  )+ylim(c(-.5, .5))


library(ggeffects)

pred <- ggpredict(
  cm1,
  terms = c(
    "distM_within [-2,0,2]",
    "distD_within [-2,0,2]"
  )
)

plot(pred)

cm2 <- lme4::glmer(
  data = cdat %>% filter(monkey=='ly'),
  family='binomial',
  trackedCloser ~ distM_within * distD_within +#duration_within +
    distM_block_mean + distD_block_mean +#duration_block_mean +
    coh +
    trial_progress + time_within +
    (1 | day_id) +
    (1 | block_id)#+
    #(1 | trial_id)
)
VarCorr((cm2))
summary(cm2)

sjPlot::plot_model(
  cm2,
  type = "est",
  title='',
  terms=term_order,
  show.values = TRUE,
  transform = NULL,
  show.p = TRUE,
  value.size = 6,
  dot.size = ps+2.5,    # point size
  line.size = ps  # CI line thickness
) + theme_classic() + 
  geom_hline(yintercept = 0, linetype='dashed')+
  scale_x_discrete(limits = rev(term_order),
                   labels=rev(c('distD', 'distM', 'distD:distM', 
                                'coh', 'time session', 'time trial')))+
  #coord_cartesian(xlim=c(-.5, .5))+
  theme(
    axis.text = element_text(size=ts),
    axis.title = element_text(size = ts)
  )+ylim(c(-.5, .5))


pred <- ggpredict(
  cm2,
  terms = c(
    "distM_within [-2,0,2]",
    "distD_within [-2,0,2]"
  )
)

plot(pred)

# selreg$len=scale(selreg$chunkLengthSec)
# selreg$distM <- scale(
#   selreg$meanRewardDistCloserDeg +
#     selreg$meanRewardDistFartherDeg
# ) / 2
# selreg$distD = scale(selreg$meanRewardDistanceGapDeg)


### PUPILS
pdat <- outP |>
  mutate(
    day_id = interaction(monkey, date, drop = TRUE),
    block_id = interaction(monkey, date, block, drop = TRUE),
    trial_id = interaction(
      monkey, date, block, originalTrialNo,
      drop = TRUE
    )
  ) |>
  group_by(block_id) |>
  mutate(
    target_block_mean =
      mean(meanTrackedTargetRewardDistDeg, na.rm = TRUE),
    target_within =
      meanTrackedTargetRewardDistDeg - target_block_mean,
    
    radial_block_mean =
      mean(meanGazeRadialErrorDeg, na.rm = TRUE),
    radial_within =
      meanGazeRadialErrorDeg - radial_block_mean,
    
    duration_block_mean =
      mean(episodeDurationSec, na.rm = TRUE),
    duration_within =
      episodeDurationSec - duration_block_mean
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

pdat$target_within=scale(pdat$target_within)
pdat$radial_within=scale(pdat$radial_within)
pdat$duration_within=scale(pdat$duration_within)
pdat$coh=scale(pdat$targetVisibility)
pdat$trial_progress=scale(pdat$trial_progress)

pm1 <- lmerTest::lmer(
  data = pdat %>% filter(monkey=='kaki'),
  meanPupilZ ~ target_within +radial_within +duration_within +
    target_block_mean +radial_block_mean +duration_block_mean +
    coh +
    trial_progress +
   # (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
#VarCorr((pm1xx))
summary(pm1)

pm2 <- lmerTest::lmer(
  data = pdat %>% filter(monkey=='lychee'),
  meanPupilRaw ~ target_within +radial_within +duration_within +
    target_block_mean +radial_block_mean +duration_block_mean +
    targetVisibility +
    trial_progress +
    #  (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
VarCorr((pm2))
summary(pm2)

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