source("setup.R")

# HMM probs

##
#TODO:
#  - collectCoPs but for these new hmm-version (collect..() should automatically add the hmm stuff)
#  - all of these analyses should be done across sessions/days

datadir = cops_model_output_root()
models=c('tidSM', 'tidSM3')
# trials: as processed by processCoPsEye
sm_trial_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'trials', full.names = T)
sm3_trial_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'trials', full.names = T)
# chunks: for analysing tracking episodes
sm_chunk_files=list.files(paste0(datadir, '/',models[1],'/processed/'),pattern = 'chunk', full.names = T)
sm3_chunk_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'chunk', full.names = T)

sm3_pup_files=list.files(paste0(datadir, '/',models[2],'/processed/'),pattern = 'pupil', full.names = T)


x = read_csv(sm_trial_files[7])

chunks=read_csv(sm_chunk_files[7])

x$monkey='ka'
x$monkey_anon='M1'
x$sessionNo = ifelse(x$trial<121, 1, ifelse(x$trial>240, 3, 2))
x$date=as.Date('2026-07-17')

### SELECTION

trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           saccPeakFrac, monkey, targetVisibility)+
  geom_hline(yintercept = 0.5, linetype='dashed')
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           peakTrackFrac, monkey, targetVisibility)+
  geom_hline(yintercept = 0.5, linetype='dashed')
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           firstTrackPeakTarget, monkey, targetVisibility)+
  geom_hline(yintercept = 0.5, linetype='dashed')
#THIS DOESN'T MAKE SENSE! EACH SESSION NEW LOCATION! So these are independent
#ylab_bias = c( 'sacc to closer frac', 'track closer frac','track closer first frac')
#xx combine may + june
# bias_sel <- summary_plots(
#   x %>% filter(sessionNo!=4),
#   #type = "bias",
#   vars=c('saccPeakFrac','peakTrackFrac', 'firstTrackPeakTarget'),
#   groupby = sessionNo,
#   col='blue',#c('#A2142F', '#D95319', '#0072BD'),
#   single_plot=T,
#   ylab=ylab_bias,
#   nrow=1,
#   #ncol=1,
#   legend_pos='bottom',
#   legend_title='block',
#   save_png = F
# )
# bias_sel$bg1



## selection regression (on averaged chunks or trials?)
chunks %>% group_by(trackedCloser) %>% summarise(mean(chunkLengthSec))
#track time by distance?
# 
summary(lm(data=chunks, chunkLengthSec~meanRewardDistCloserDeg+meanRewardDistanceGapDeg
))


#selreg = read_csv(paste0(datdir,'/ly_jul29_hmm_chunks.csv'))
selreg=chunks
#selreg$block = ifelse(selreg$trial<121, 1, ifelse(selreg$trial>240, 3, 2))

#mean-center
selreg$trial=scale(selreg$trial)
#selreg$chunk=mc(selreg$chunk)
selreg$len=scale(selreg$chunkLengthSec)
selreg$distM <- scale(
  selreg$meanRewardDistCloserDeg +
    selreg$meanRewardDistFartherDeg
) / 2
selreg$distD = scale(selreg$meanRewardDistanceGapDeg)

#choice
summary(
  lme4::glmer(data=selreg,
                  trackedCloser~distM*distD+trial + (1|block),
                  family='binomial')
)
#track length
summary(
  lmerTest::lmer(data=selreg,
              chunkLengthSec~distM*distD+trial+(1|block))
)

sr1=selreg %>% filter(block==1)
sr2=selreg %>% filter(block==2)
sr3=selreg %>% filter(block==3)

summary(
  glm(data=sr1, 
      trackedCloser~distM*distD*len+trial,
      family = binomial)
)
summary(
  glm(data=sr2, 
      trackedCloser~distM*distD+trial+len,
      family = binomial)
)
summary(
  glm(data=sr3, 
      trackedCloser~distM*distD+trial+len,
      family = binomial)
)

### PUPILS
#pup=read_csv(sm3_pup_files[1])

pup <- read_csv(sm3_pup_files[1]) |>
  mutate(
    #trial_id = interaction(monkey, date, block, trial, drop = TRUE),
    #block_id = interaction(monkey, date, block, drop = TRUE),
    z_target_dist = as.numeric(scale(meanTrackedTargetRewardDistDeg)),
    z_radial_error = as.numeric(scale(meanGazeRadialErrorDeg)),
    z_duration = as.numeric(scale(episodeDurationSec)),
    z_coh = as.numeric(scale(targetVisibility)),
    z_trialDay=as.numeric(scale(trial))
  )


m <- lmerTest::lmer(
  meanPupilZ ~z_target_dist +z_radial_error + z_duration + z_coh + z_trialDay +
    (1 | block),
  data = pup
)
# xx THis is what we want:
#(1 | day_id / block)

summary(m)

library(sjPlot)
plot_model(
  m,
  type = "est",
  terms = c("z_target_dist", "z_radial_error", "z_trialDay"),
  transform = NULL,
  show.values = TRUE,
  show.p = TRUE,
  ci.lvl = 0.95,
  axis.labels = c(
    "Tracked-target distance",
    "Gaze radial error",
    "trial number"
  ),
  title = "Predictors of mean pupil size",
  axis.title = "Change in pupil size (SD)"
)+theme_classic()


library(ggeffects)

# larger coh -> 
plot(
  ggpredict(m, terms = "z_target_dist [-2:2 by=0.25]")
) + labs(x = "Tracked-target distance (SD)", y = "Predicted pupil size (SD)")

plot(
  ggpredict(m, terms = "z_coh [-1.5:1.5 by=0.25]")
) + labs(x = "coherence", y = "Predicted pupil size (SD)")

plot(
  ggpredict(m, terms = "z_radial_error [-2:2 by=0.25]")
) + labs(x = "Gaze radial error (SD)", y = "Predicted pupil size (SD)")

plot(
  ggpredict(m, terms = "z_duration [-2:2 by=0.25]")
) + labs(x = "Episode duration (SD)", y = "Predicted pupil size (SD)")

### TRACKING METRICS

summary(x$trackBiasDeg)
t.test(x$trackBiasDeg)
ggplot(data=x, aes(y=trackBiasDeg))+
  geom_boxplot()+
  geom_hline(yintercept = 0, linetype='dashed')+
  theme_classic()


summary(x$trackGaussSpecificBiasDeg)
t.test(x$trackGaussSpecificBiasDeg)
ggplot(data=x, aes(y=trackGaussSpecificBiasDeg))+
  geom_boxplot()+
  geom_hline(yintercept = 0, linetype='dashed')+
  theme_classic()


summary(x$trackErrorDeg)
summary(x$trackVariabilityDeg)

## by diff
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           trackBiasDeg, monkey, targetVisibility)+
  geom_hline(yintercept = 0, linetype='dashed')
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           trackScreenCenterBiasDeg, monkey, targetVisibility)+
  geom_hline(yintercept = 0, linetype='dashed')
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           trackGaussSpecificBiasDeg, monkey, targetVisibility)+
  geom_hline(yintercept = 0, linetype='dashed')
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           trackErrorDeg, monkey, targetVisibility)
trial_plot(x %>% filter(backgroundNoiseLvl>0), 
           trackVariabilityDeg, monkey, targetVisibility)

## by session: 
#THIS DOESN'T MAKE SENSE! EACH SESSION NEW LOCATION!

# ylab_track = c('track center Bias (deg)', 'track Rew Bias','track Error (deg)', 'track Var. (deg)')
# bias_tra <- summary_plots( # i think this might be wrong due to no bootstrap..but it seems to produce (almost) identical res..
#   x %>% filter(sessionNo!=4),
#   #type = "bias",
#   vars=c('trackScreenCenterBiasDeg', 'trackGaussSpecificBiasDeg',
#          'trackErrorDeg', 'trackVariabilityDeg'),#, 'trackErrorRmsDeg'),
#   groupby = sessionNo,
#   col='blue',#c('#A2142F', '#D95319', '#0072BD'),
#   single_plot=T,
#   ylab=ylab_track,
#   nrow=1,
#   #ncol=1,
#   legend_pos='bottom',
#   legend_title='block',
#   save_png = F
# )

## by distance

#overall bias
biasXD = pivot_dist_bootstrap(
  x,
  trackBiasDeg,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
# biasXD$mean=px2deg((biasXD$mean))
# biasXD$se = px2deg(biasXD$se)
pool_plot(biasXD,trackBiasDeg,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')+
  geom_hline(yintercept = 0, linetype='dashed')


# Screen center bias
biasCXD = pivot_dist_bootstrap(
  x,
  trackScreenCenterBiasDeg,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
# biasCXD$mean=px2deg((biasCXD$mean))
# biasCXD$se = px2deg(biasCXD$se)
pool_plot(biasCXD,trackScreenCenterBiasDeg,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')+
  geom_hline(yintercept = 0, linetype='dashed')

#rew-specific bias
biasRXD = pivot_dist_bootstrap(
  x,
  trackGaussSpecificBiasDeg,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
# biasRXD$mean=px2deg((biasRXD$mean))
# biasRXD$se = px2deg(biasRXD$se)
pool_plot(biasRXD,trackGaussSpecificBiasDeg,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')+
  geom_hline(yintercept = 0, linetype='dashed')

#error
errXD = pivot_dist_bootstrap(
  x,
  trackErrorDeg,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
# errXD$mean=px2deg((errXD$mean))
# errXD$se = px2deg(errXD$se)
pool_plot(errXD,trackErrorDeg,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')


#variability
varXD = pivot_dist_bootstrap(
  x,
  trackVariabilityDeg,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
# varXD$mean=px2deg((varXD$mean))
# varXD$se = px2deg(varXD$se)
pool_plot(varXD,trackVariabilityDeg,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')



#chunks

