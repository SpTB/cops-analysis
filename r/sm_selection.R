source("setup.R")

## sm: selection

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
# tracking segments (chunks)
sm_chunk_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'chunk', full.names = T)
sm3_chunk_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'chunk', full.names = T)

#### OLD VIS
ts=24
ps=17
x<- map_dfr(sm3_trial_files, function(file) {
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


## sacc first

#coh
sacFracCoh <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "saccPeakFrac",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "validSamples"
)
pool_plot(
  summary_data = sacFracCoh,
  var =  saccPeakFrac,
  group = monkey,
  group2 = targetVisibility,
  col='red',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = .5, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

#block
sacFracBlo <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN', block<4),
  value_prefix = "saccPeakFrac",
  group_cols = c("monkey","block"),
  count_prefix = "validSamples"
)
pool_plot(
  summary_data = sacFracBlo,
  var =  saccPeakFrac,
  group = monkey,
  group2 = block,
  col='blue',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = .5, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

## track frac
#coh
peakFracCoh <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "validSamples"
)
source(file.path(cops_r_root, "functions/plot_func.R"))
pool_plot(
  summary_data = peakFracCoh,
  var =  peakTrackFrac,
  group = monkey,
  group2 = targetVisibility,
  col='red',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = .5, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

#block
peakFracBlo <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN', block<4),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey","block"),
  count_prefix = "validSamples"
)
source(file.path(cops_r_root, "functions/plot_func.R"))
pool_plot(
  summary_data = peakFracBlo,
  var =  peakTrackFrac,
  group = monkey,
  group2 = block,
  col='blue',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = .5, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())

## track first frac
trackFirstCoh <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "firstTrackPeakTarget",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "validSamples"
)
pool_plot(
  summary_data = trackFirstCoh,
  var =  firstTrackPeakTarget,
  group = monkey,
  group2 = targetVisibility,
  col='red',
  lines=T,
  legend='simple' #'detailed'
)+ geom_hline(yintercept = .5, linetype='dashed')+
  theme(axis.text=element_text(size=ts),
        axis.title = element_blank())



# trial_plot(x %>% filter(backgroundNoiseLvl>0), 
#            saccPeakFrac, monkey, targetVisibility, col='red')+
#   geom_hline(yintercept = 0.5, linetype='dashed')
# trial_plot(x %>% filter(backgroundNoiseLvl>0), 
#            peakTrackFrac, monkey, targetVisibility)+
#   geom_hline(yintercept = 0.5, linetype='dashed')
# trial_plot(x %>% filter(backgroundNoiseLvl>0), 
#            firstTrackPeakTarget, monkey, targetVisibility)+
#   geom_hline(yintercept = 0.5, linetype='dashed')

#### REGRESSION

outC2 = map_dfr(sm_chunk_files,
                ~read_csv(.x, show_col_types=F))
outC <- map_dfr(sm3_chunk_files,
                ~ read_csv(.x, show_col_types = FALSE)
)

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
cdat$distMz_within=scale(cdat$distM_within)
cdat$distDz_within=scale(cdat$distD_within)
cdat$coh = scale(cdat$targetVisibility)
cdat$time_within = scale(cdat$time_within)
cdat$trial_progress=scale(cdat$trial_progress)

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

# main effect
predD <- ggpredict(
  cm2,
  terms = c(
    "distD_within [-5,0,10]"
  )
)
predM <- ggpredict(
  cm2,
  terms = c(
    "distM_within [-10,0,5]"
  )
)


p1 <- as.data.frame(predD) %>%
  mutate(condition = "difference")

p2 <- as.data.frame(predM) %>%
  mutate(condition = "average")


# Combine
main <- bind_rows(p1, p2)

main <- main %>%
  mutate(
    x_original = ifelse(
      condition == "difference",
      x + mean(cdat$distD_block_mean, na.rm = TRUE),
      x + mean(cdat$distM_block_mean, na.rm = TRUE)
    )
  )

# Plot
ggplot(
  main,
  aes(
    x = x_original,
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
  geom_hline(
    yintercept = 0.5,
    linetype = "dashed"
  ) +
  labs(
    x = "Distance (deg)",
    y = "Predicted switch to closer (%)",
    color = NULL,
    fill = NULL
  ) +
  theme_classic(base_size = 15) +
  facet_wrap(~condition)




plot(pred)

pred <- ggpredict(
  cm1,
  terms = c(
    "distD_within [-2,0,2]",
    "distM_within [-2,0,2]"
  )
)

plot(pred)

pred <- ggpredict(
  cm1,
  terms = c(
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