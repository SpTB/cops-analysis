source("setup.R")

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
#coh
cols=c('#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30')

# trials: as processed by processCoPsEye
sm_trial_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'trials', full.names = T)
sm3_trial_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'trials', full.names = T)
# tracking segments (chunks)
#sm_tra_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'tracking', full.names = T)
sm3_tra_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'tracking', full.names = T)


#### OLD VIS
ts=24
ps=17
t<- map_dfr(sm3_trial_files, function(file) {
  info <- str_match(
    basename(file),
    "^([A-Za-z]{2})_(\\d{4}\\.\\d{2}\\.\\d{2})_"
  )
  read_csv(file, show_col_types = FALSE) |>
    mutate(
      monkey = tolower(info[1, 2]),
      date = info[1, 3],
      source_csv = basename(file),
      .before = 1
    )
})

coh_vals = c(.6,.7,.8,.9,1)
t=t %>% filter(targetVisibility %in% coh_vals)
t$validSamples=t$nSamples*t$inBoundsFrac


## general track bias
gxc <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackBiasDeg",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "isTracking"
)

pool_plot(
  summary_data = gxc,
  var =  trackBiasDeg,
  group = monkey,
  group2 = targetVisibility,
  #col=('red',
  col=cols,
  lines=F,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = 0, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

ggsave(cops_results_path("posters/simco26/basic/gen_bias.pdf"),
       #  plot = p,
       device = cairo_pdf,
       width = 6,
       height = 4,
       units = "in"
)
## tracking bias


bxc <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackGaussSpecificBiasDeg",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "isTracking"
)
pool_plot(
  summary_data = bxc,
  var =  trackGaussSpecificBiasDeg,
  group = monkey,
  group2 = targetVisibility,
  #col=('red',
  col=cols,
  lines=F,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = 0, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())



#dist (general)
gxd = pivot_dist_bootstrap(
  t,
  trackBiasDeg,
  group_cols= c("monkey"),
  n_boot = 2000,
  seed = 1
)

pool_plot(
  gxd,
  trackBiasDeg,
  monkey,
  tracked_dist_name, col='red',
  lines=F,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = 0, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())


#dist (spec)
bxd = pivot_dist_bootstrap(
  t,
  trackGaussSpecificBiasDeg,
  group_cols= c("monkey"),
  n_boot = 2000,
  seed = 1
)

pool_plot(
  bxd,
  trackGaussSpecificBiasDeg,
  monkey,
  tracked_dist_name, col='purple',
  lines=T,
  legend='simple' #'detailed'
  )+ geom_hline(yintercept = 0, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

#block
bxd = pivot_dist_bootstrap(
  t,
  trackGaussSpecificBiasDeg,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  bxd,
  trackGaussSpecificBiasDeg,
  monkey,
  tracked_dist_name, col='purple',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = 0, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

## tracking error

#coh
exc <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackErrorDeg",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "isTracking"
)
pool_plot(
  summary_data = exc,
  var =  trackErrorDeg,
  group = monkey,
  group2 = targetVisibility,
  col=cols,#'red',
  lines=F,
  legend='simple' #'detailed'
)+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())
#save 
ggsave(cops_results_path("posters/simco26/basic/error.pdf"),
#  plot = p,
  device = cairo_pdf,
  width = 6,
  height = 4,
  units = "in"
)

#dist
exd = pivot_dist_bootstrap(
  t,
  trackErrorDeg,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  exd,
  trackErrorDeg,
  monkey,
  tracked_dist_name, col='purple',
  lines=T,
  legend='simple' #'detailed'
)+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

pred2 <- ggpredict(
  tm2,
  terms = c(
    "distD_within [-2,0,2]",
    "distM_within [-2,0,2]"
  )
)

## tracking variability

#coh
exv <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackVariabilityDeg",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "isTracking"
)
pool_plot(
  summary_data = exv,
  var =  trackVariabilityDeg,
  group = monkey,
  group2 = targetVisibility,
  col='red',
  lines=T,
  legend='simple' #'detailed'
)+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())


#dist
exv = pivot_dist_bootstrap(
  t,
  trackVariabilityDeg,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  exv,
  trackVariabilityDeg,
  monkey,
  tracked_dist_name, col='purple',
  lines=T,
  legend='simple' #'detailed'
)+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())



#### REGRESSION

# outT2 = map_dfr(sm_chunk_files,
#                 ~read_csv(.x, show_col_types=F))
outT <- map_dfr(sm3_tra_files,
                 ~ read_csv(.x, show_col_types = FALSE)
)
tdat = outT %>% 
  mutate(
    day_id = interaction(monkey, date, drop = TRUE),
    block_id = interaction(monkey, date, block, drop = TRUE),
    trial_id = interaction(
      monkey, date, block, originalTrialNo,
      drop = TRUE),
    trackedDist = meanTrackedTargetRewardDistDeg,
    otherDist = 2 * distM - trackedDist,
    relativeAdvantage = otherDist - trackedDist,
    targetSeparationDeg = sqrt(pmax(0,trackedDist^2 + otherDist^2 -
          2 * trackedDist * meanOtherProjectionOntoRewardDeg))
  )|>
  group_by(block_id) |>
  mutate(
    distM_block_mean =
      mean(distM, na.rm = TRUE),
    distM_within =
      distM- distM_block_mean,
    trackD_block_mean =
      mean(trackedDist, na.rm = TRUE),
    trackD_within =
      trackedDist - trackD_block_mean,
    # Un->R dist
    untrackD_block_mean =
      mean(otherDist, na.rm = TRUE),
    untrackD_within =
      otherDist - untrackD_block_mean,
    #target separation
    tsep_block_mean =
      mean(targetSeparationDeg, na.rm = TRUE),
    tsep_within =
      targetSeparationDeg- tsep_block_mean,
    #center proj
    centerProj_block_mean =
      mean(meanCenterProjectionOntoRewardDeg, na.rm = TRUE),
    centerProj_within =
      meanCenterProjectionOntoRewardDeg - centerProj_block_mean,
    # other proj
    otherProj_block_mean =
      mean(meanOtherProjectionOntoRewardDeg, na.rm = TRUE),
    otherProj_within =
      meanOtherProjectionOntoRewardDeg - otherProj_block_mean,

    #rel ad
    relAd_block_mean =
      mean(relativeAdvantage, na.rm = TRUE),
    relAd_within =
      relativeAdvantage - relAd_block_mean,
    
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

tdat$trackD_withinz=scale(tdat$trackD_within)
tdat$untrackD_withinz=scale(tdat$untrackD_within)
tdat$tsep_withinz = scale(tdat$tsep_within)

tdat$centerProj_withinz = scale(tdat$centerProj_within)
tdat$otherProj_withinz = scale(tdat$otherProj_within)
tdat$relAd_withinz=scale(tdat$relAd_within)
tdat$coh = scale(tdat$targetVisibility)
tdat$time_within = scale(tdat$time_within)
#tdat$trial_progress=cdat$trial_progress # careful...
tdat$time_day=scale(tdat$trial_progress)
tdat$len=scale(tdat$chunkLengthSec)

within_sds <- tdat |>
  group_by(monkey) %>% 
  summarise(
    trackD = sd(trackD_within, na.rm = TRUE),
    untrackD = sd(untrackD_within, na.rm = TRUE),
    tsep = sd(tsep_within, na.rm = TRUE),
    otherProj = sd(otherProj_within, na.rm = TRUE),
    centerProj = sd(centerProj_within, na.rm = TRUE)
  )

tm1 <- lmerTest::lmer(
  data = tdat %>% filter(monkey=='ka'),
  #family='binomial',
  trackGaussSpecificBiasDeg ~ trackD_withinz + untrackD_withinz+ tsep_withinz+#relAd_within +#duration_within +
    scale(trackD_block_mean) + scale(untrackD_block_mean) + scale(tsep_block_mean)+ +#duration_block_mean +
    coh + len +
    time_day +  time_within +
   # (1 | day_id) +
    (1 | block_id) +
      (1 | trial_id)
)
#VarCorr((tm1))
summary(tm1)

tm2 <- lmerTest::lmer(
  data = tdat %>% filter(monkey=='ly'),
  #family='binomial',
  trackGaussSpecificBiasDeg ~ trackD_withinz + untrackD_withinz+ tsep_withinz+#relAd_within +#duration_within +
   # trackD_block_mean + untrackD_block_mean +
    coh +
    time_day +  time_within +
     (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)

summary(tm2)

#params
library(sjPlot)

term_order <- c(
  "trackD_withinz",
  "untrackD_withinz",
  #"distM_within:distD_within",
  "coh",
  "time_day",
  "time_within"
)

sjPlot::plot_model(
  tm1,
  type = "est",
  title='',
  terms=term_order,
  show.values = TRUE,
  transform = NULL,
  show.p = TRUE,
  value.size = 6,
  dot.size = 4,    # point size
  #line.size = ps  # CI line thickness
) + theme_classic() + 
  geom_hline(yintercept = 0, linetype='dashed')+
  scale_x_discrete(limits = rev(term_order),
                   labels=rev(c('Tr->R', 'Un->R', 
                                'coh', 'time session', 'time trial')))+
  #coord_cartesian(xlim=c(-.5, .5))+
  theme(
    axis.text = element_text(size=ts),
    axis.title = element_text(size = ts)
  )+ylim(c(-.5, .5))


predt1 <- ggpredict(
  tm2,
  terms = c(
    "trackD_within [-10,0,5]"
  )
) 

predu1 <- ggpredict(
  tm2,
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
    labels = function(x) round(x + mean(tdat$trackedDist))
  ) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed"
  ) +
  labs(
    x = "Distance (deg)",
    y = "Predicted Tracking Bias (deg)",
    color = NULL,
    fill = NULL
  ) +
  theme_classic(base_size=15)




plot(predt1)+
  scale_x_continuous(
   # breaks = c(-2, 0, 2),
    #  labels = c("0", "10", "20") #* sd(tdat$trackedDist)
    labels = function(x) round(x  + mean(tdat$trackedDist))
  ) +
  xlab("T(track)->Rew dist (deg)")+
  geom_hline(yintercept = 0, linetype='dashed')


predt2 <- ggpredict(
  tm2,
  terms = c(
    "trackD_within [-10,0,5]"
  )
) 
plot(predt2)+
  scale_x_continuous(
    # breaks = c(-2, 0, 2),
    #  labels = c("0", "10", "20") #* sd(tdat$trackedDist)
    labels = function(x) round(x  + mean(tdat$trackedDist))
  ) +
  xlab("T(track)->Rew dist (deg)")+
  geom_hline(yintercept = 0, linetype='dashed')



predu1 <- ggpredict(
  tm1,
  terms = c(
    "untrackD_within [-10,0,5]"
  )
) 
plot(predu1)+
  scale_x_continuous(
    # breaks = c(-2, 0, 2),
    #  labels = c("0", "10", "20") #* sd(tdat$trackedDist)
    labels = function(x) round(x  + mean(tdat$trackedDist))
  ) +
  xlab("T(un)->Rew dist (deg)")+
  geom_hline(yintercept = 0, linetype='dashed')


predu2 <- ggpredict(
  tm2,
  terms = c(
    "untrackD_within [-10,0,5]"
  )
) 

plot(predu2)+
  scale_x_continuous(
    # breaks = c(-2, 0, 2),
    #  labels = c("0", "10", "20") #* sd(tdat$trackedDist)
    labels = function(x) round(x  + mean(tdat$trackedDist))
  ) +
  xlab("T(track)->Rew dist (deg)")+
  geom_hline(yintercept = 0, linetype='dashed')



##  trackBias + regressing out center bias

# xx maybe instead of otherProj use distance from tracked?
  
# tdat <- outT |>
#   mutate(
#     day_id = interaction(
#       monkey, date,
#       drop = TRUE
#     ),
#     
#     block_id = interaction(
#       monkey, date, block,
#       drop = TRUE
#     ),
#     
#     trial_id = interaction(
#       monkey, date, block, originalTrialNo,
#       drop = TRUE
#     ),
#     
#     # Reward-distance configuration
#     trackedDist = meanTrackedTargetRewardDistDeg,
#     otherDist = 2 * distM - trackedDist,
#     relativeAdvantage = otherDist - trackedDist,
#     
#     # Directional geometry projected onto the reward axis
#     centerProjection =
#       meanCenterProjectionOntoRewardDeg,
#     
#     otherProjection =
#       meanOtherProjectionOntoRewardDeg
#   ) |>
#   
#   # Within-block versus between-block decomposition
#   group_by(monkey, block_id) |>
#   mutate(
#     distM_block_mean =
#       mean(distM, na.rm = TRUE),
#     
#     distM_within =
#       distM - distM_block_mean,
#     
#     trackD_block_mean =
#       mean(trackedDist, na.rm = TRUE),
#     
#     trackD_within =
#       trackedDist - trackD_block_mean,
#     
#     untrackD_block_mean =
#       mean(otherDist, na.rm = TRUE),
#     
#     untrackD_within =
#       otherDist - untrackD_block_mean,
#     
#     relAd_block_mean =
#       mean(relativeAdvantage, na.rm = TRUE),
#     
#     relAd_within =
#       relativeAdvantage - relAd_block_mean,
#     
#     centerProj_block_mean =
#       mean(centerProjection, na.rm = TRUE),
#     
#     centerProj_within =
#       centerProjection - centerProj_block_mean,
#     
#     otherProj_block_mean =
#       mean(otherProjection, na.rm = TRUE),
#     
#     otherProj_within =
#       otherProjection - otherProj_block_mean,
#     
#     chunkTime_block_mean =
#       mean(chunkTimeWithinTrialSec, na.rm = TRUE),
#     
#     time_within =
#       chunkTimeWithinTrialSec - chunkTime_block_mean
#   ) |>
#   ungroup() |>
#   
#   # Trial number across blocks within each day
#   group_by(monkey, day_id) |>
#   mutate(
#     trial_day_factor = interaction(
#       block,
#       originalTrialNo,
#       drop = TRUE,
#       lex.order = TRUE
#     ),
#     
#     trialDay = as.integer(trial_day_factor),
#     
#     trial_progress = {
#       trial_min <- min(trialDay, na.rm = TRUE)
#       trial_span <- max(trialDay, na.rm = TRUE) - trial_min
#       
#       if (is.finite(trial_span) && trial_span > 0) {
#         (trialDay - trial_min) / trial_span
#       } else {
#         rep(0, n())
#       }
#     }
#   ) |>
#   ungroup() |>
#   select(-trial_day_factor)
# 
# tdat$trackD_withinz=scale(tdat$trackD_within)
# tdat$untrackD_withinz=scale(tdat$untrackD_within)
# 
# tdat$relAd_within=scale(tdat$relAd_within)
# tdat$coh = scale(tdat$targetVisibility)
# tdat$time_within = scale(tdat$time_within)
# #tdat$trial_progress=cdat$trial_progress # careful...
# tdat$time_day=scale(tdat$trial_progress)
# tdat$len=scale(tdat$chunkLengthSec)
# 
# tdat <- tdat |>
#   mutate(trackBiasFraction = trackBiasDeg / trackedDist)
# 
# t$centerProj_withinz=scale(tdat$centerProj_within)
  
tm1_direct <- lmerTest::lmer(
  data = tdat |> filter(monkey == "ka") |> 
    filter(trackedDist>2, trackedDist>trackBiasDeg),
  trackBiasDeg ~  trackD_withinz +untrackD_withinz +#tsep_withinz+
    centerProj_withinz +otherProj_withinz +
   # trackD_block_mean +untrackD_block_mean + #tsep_block_mean+
    #centerProj_block_mean +otherProj_block_mean +
    coh +
    len +
    trial_progress +time_within +
   # (1 |day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
summary(tm1_direct)

performance::check_collinearity(tm1_direct)


tm2_direct <- lmerTest::lmer(
  data = tdat |> filter(monkey == "ly")|> 
    filter(trackedDist>2, trackedDist>trackBiasDeg),
  trackBiasDeg ~  trackD_withinz +untrackD_withinz +#tsep_withinz+
    centerProj_withinz +otherProj_withinz +
    # trackD_block_mean +untrackD_block_mean + #tsep_block_mean+
    # centerProj_block_mean +otherProj_block_mean +
    coh +
    len +
    trial_progress +time_within +
     (1 |day_id) +
    (1 | block_id) +
    (1 | trial_id)
)

summary(tm2_direct)
performance::check_collinearity(tm2_direct)



# target separation: use separation + alignment instead of otherProj?
tdat <- tdat |>
  mutate(
    targetSeparationDeg = sqrt(
      pmax(
        0,
        trackedDist^2 + otherDist^2 -
          2 * trackedDist * otherProjection
      )
    )
  )
tdat$otherAlignment = tdat$otherProjection / (tdat$targetSeparationDeg+.01)

tdat$otherAlignmentz = scale(tdat$otherAlignment)
tdat$targetSeparationDegz = scale(tdat$targetSeparationDeg)



#comparison

d <- tdat |>
  mutate(
    trackedBin = cut(
      trackedDist,
      breaks = c(-Inf, 3.5, 2 * 3.5, Inf),
      labels = c("Near", "Mid", "Far")
    )
  )

m_bin <- lmerTest::lmer(
  trackGaussSpecificBiasDeg ~
    trackedBin +
    otherDist +
    targetVisibility +
    #duration_within +
    (1 | block_id) +
    (1 | trial_id),
  data = d,
  weights = chunkLengthSec
)

emmeans::emmeans(m_bin, ~ trackedBin)
#-> bootstrap eff is confounded

## searching for the confound
analysis_data <- d |>
  filter(
    complete.cases(
      trackGaussSpecificBiasDeg,
      trackedBin,
      otherDist,
      targetVisibility,
      backgroundNoiseLvl,
     # duration_within,
      block_id,
      trial_id,
      chunkLengthSec
    )
  ) |>
  mutate(
    trackedBin = factor(
      trackedBin,
      levels = c("Near", "Mid", "Far")
    )
  )

far_near <- function(model) {
  em <- emmeans::emmeans(model, ~ trackedBin)
  
  as.data.frame(
    emmeans::contrast(
      em,
      method = list(
        "Far - Near" = c(-1, 0, 1)
      )
    )
  )
}

m0 <- lmerTest::lmer(
  trackGaussSpecificBiasDeg ~
    trackedBin +
    (1 | block_id) +
    (1 | trial_id),
  data = analysis_data,
  weights = chunkLengthSec,
  REML = FALSE
)

m_other <- update(
  m0,
  . ~ . + otherDist
)

m_condition <- update(
  m_other,
  . ~ . +
    targetVisibility 
)

contrast_path <- bind_rows(
  far_near(m0)        |> mutate(model = "Bin only"),
  far_near(m_other)   |> mutate(model = "+ Other-target distance"),
  far_near(m_condition) |> mutate(model = "+ Difficulty conditions")#,
#  far_near(m_duration)  |> mutate(model = "+ Chunk duration")
) |>
  select(model, estimate, SE, lower.CL, upper.CL)

contrast_path




#spline model
m_spline <- lmerTest::lmer(
  trackGaussSpecificBiasDeg ~
    splines::ns(trackedDist, df = 3) +
    splines::ns(otherDist, df = 3) +
    targetVisibility +
    #duration_within +
    (1 | block_id) +
    (1 | trial_id),
  data = d %>% filter(monkey=='ly'),
  weights = chunkLengthSec,
  REML = FALSE
)

m_linear <- lmerTest::lmer(
  trackGaussSpecificBiasDeg ~
    trackedDist +
    otherDist +
    targetVisibility +
   # duration_within +
    (1 | block_id) +
    (1 | trial_id),
  data = d %>% filter(monkey=='ka'),
  weights = chunkLengthSec,
  REML = FALSE
)

anova(m_linear, m_spline)

spline_pred <- ggeffects::ggpredict(
  m_spline,
  terms = "otherDist [all]"
)

plot(spline_pred) +
  labs(
    x = "Tracked-target distance from reward (deg)",
    y = "Predicted Gaussian-specific bias (deg)"
  ) +
  theme_classic(base_size = 13) + 
  coord_cartesian(xlim=c(0,15))


###
tmx1 <- lmerTest::lmer(
  data = tdat %>% filter(monkey=='ka'),
  #family='binomial',
  trackGaussSpecificBiasDeg ~ trackedDist + otherDist+ targetSeparationDeg+#relAd_within +#duration_within +
    #scale(trackD_block_mean) + scale(untrackD_block_mean) + scale(tsep_block_mean)+ +#duration_block_mean +
    coh + len +
    time_day +  time_within +
    # (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
fixef(tmx1)

tmx2 <- lmerTest::lmer(
  data = tdat %>% filter(monkey=='ly'),
  #family='binomial',
  trackGaussSpecificBiasDeg ~ trackedDist + otherDist+ targetSeparationDeg+#relAd_within +#duration_within +
    #scale(trackD_block_mean) + scale(untrackD_block_mean) + scale(tsep_block_mean)+ +#duration_block_mean +
    coh + len +
    time_day +  time_within +
    # (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
fixef(tmx2)



tmx1_dir <- lmerTest::lmer(
  data = tdat %>% filter(monkey=='ka'),
  #family='binomial',
  trackBiasDeg ~ trackedDist + otherDist+ targetSeparationDeg+ +#duration_within +
    meanCenterProjectionOntoRewardDeg + meanOtherProjectionOntoRewardDeg+
    #scale(trackD_block_mean) + scale(untrackD_block_mean) + scale(tsep_block_mean)+ +#duration_block_mean +
    coh + len +
    time_day +  time_within +
    # (1 | day_id) +
    (1 | block_id) +
    (1 | trial_id)
)
summary(tmx1_dir)