source("setup.R")

source(file.path(cops_r_root, "functions/plot_func.R"))
source(file.path(cops_r_root, "functions/bootstrap_func.R"))

library('tidyverse')
library('rlang')
#
lw=1.15#linewidth
ps=4#pointsize
prs = 1.2 # point-range size
txt_ax=13 # axis text
txt_leg=12 # legend text
txt_axtit = 15 #axes title text

dka="Mar25Apr27"
dly="Mar25Apr27"
#daily sums
x=load_sums(dka)
p = load_pars(dka)
t = load_trials(dka, dly)

x$monkey_anon=ifelse(x$monkey=='kaki', 'M1', 'M2')
t$monkey_anon=ifelse(t$monkey=='kaki', 'M1', 'M2')


#iri
iri1 = read_csv(cops_data_path("ka_csv/ka_Mar25Apr27_iri.csv"))
iri2 = read_csv(cops_data_path("ly_csv/ly_Mar25Apr27_iri.csv"))
iri1$monkey='kaki'
iri2$monkey='lychee'
iri = bind_rows(iri1,iri2)
iri$date <- as.Date(iri$sessionDate, format = "%d-%b-%Y")


#iri
plot(density(iri1$iriSec[iri1$iriSec<5]))
lines(density(iri2$iriSec[iri2$iriSec<5]), col='green')
hist(iri1$iriSec[iri1$iriSec<5])
hist(iri2$iriSec[iri2$iriSec<5])

iri$iriSec2 = iri$iriSec - .4# interval minus the length of reward
meds <- iri %>%
  filter(iriSec2 < 5) %>%
  group_by(monkey) %>%
  summarise(med = median(iriSec2, na.rm = TRUE)) %>% 
  mutate(ypos=c(1,2),
         xpos=c(12000, 10000))

ggplot(data = iri %>% filter(iriSec2 < 5),
       aes(y = iriSec, group = monkey, color = monkey)) +
  geom_histogram(fill = "white") +
  coord_flip() +
  theme_classic() +
  geom_text(data = meds,
            aes(x = xpos, y = 1, label = paste0('median = ',round(med,2),' s.'), color = monkey),
            hjust = -0.2,show.legend = FALSE)
ggplot(data=iri, aes(y=iriSec, group=monkey, color=monkey))

#trial witnin day
t <- t %>%
  arrange(date, sessionNo, trialNo) %>%
  group_by(date, monkey) %>%
  mutate(trialDay = row_number()) %>%
  ungroup()
t <- t %>%
  mutate(
    trial_bin = factor(pmin((trialDay - 1) %/% 120 + 1, 4))
  )

#x = x%>% filter(!is.na(meanDistPx))
#x2 =  read_csv(cops_data_path("ka_csv/poolSum.csv"))
# all (across all sessions/days)
#a =  read_csv(cops_data_path("ka_csv/ka_all_trialAgg.csv"))
#a2 =  read_csv(cops_data_path("ka_csv/ka_all_poolSum.csv"))


# a$date = NA
# a2$date = NA
# a$startTime=NA

#separate..
xm = x %>%  filter(stat=='mean')
#pm = p %>%  filter(stat=='mean')

# ntrials..
ggplot(xm, aes(x = date,y = nTrials, color=monkey)) +
  geom_point(size=ps) +
  geom_line(linewidth=lw)+
  theme_classic()+
  theme(
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    legend.text = element_text(size=txt_leg))

# in bounds
ggplot(xm, aes(x = date,y = inBoundsFrac, color=monkey)) +
  geom_point(size=ps) +
  geom_line(linewidth=lw)+
  theme_classic()+
  theme(
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    legend.position = '')+
  ylab('Fraction valid timepoints')

trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
           inBoundsFrac, monkey, backgroundNoiseLvl)

# reward
ggplot(xm, aes(x = date,y = nRewardEvents, color=monkey)) +
  geom_point(size=ps) +
  geom_line(linewidth=lw)+
  theme_classic()+
  theme(
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    legend.position = '')+
  ylab('Rewarded events/trial')

# reward threshold
ggplot(p, aes(x = date,y = rewardThreshold, color=monkey)) +
  geom_point(size=ps) +
  geom_line(linewidth=lw)+
  theme_classic()+
  theme(
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    legend.position = '')+
  ylab('Rewarded events/trial')

## DISTANCE
x$distFixPeakDeg=px2deg(x$distFixPeak)
x$distFixMidDeg=px2deg(x$distFixMid)
x$distPermDeg=px2deg(x$distPerm)

xt <- x %>%
pivot_wider(id_cols=c('date', 'monkey_anon'),
              names_from = stat, 
              values_from = c(meanDistDeg, distFixPeakDeg, distFixMidDeg, distPermDeg))

ggplot(xt, aes(x = date)) +
  # Ribbon for meanDistPx
  geom_ribbon(
    aes(
      ymin = meanDistDeg_mean - 2 * meanDistDeg_se,
      ymax = meanDistDeg_mean + 2 * meanDistDeg_se
    ),
    fill = "grey70",
    alpha = 0.2
  ) +
  geom_ribbon(
    aes(ymin = distFixPeakDeg_mean - 2 * distFixPeakDeg_se,
        ymax = distFixPeakDeg_mean + 2 * distFixPeakDeg_se),
    alpha = 0.1,
    fill='blue'
  )+
  geom_ribbon(
    aes(ymin = distFixMidDeg_mean - 2 * distFixMidDeg_se,
        ymax = distFixMidDeg_mean + 2 * distFixMidDeg_se),
    alpha = 0.1,
    fill='orange'
  )+
  geom_ribbon(
    aes(ymin = distPermDeg_mean - 2 * distPermDeg_se,
        ymax = distPermDeg_mean + 2 * distPermDeg_se),
    alpha = 0.1,
    fill='green'
  )+
  geom_point(aes(y = meanDistDeg_mean)) +
  geom_line(aes(y = meanDistDeg_mean, color = "Mean Distance")) +
  geom_line(aes(y = distFixPeakDeg_mean, color = "Fix Peak"), linetype = 'dashed') +
  geom_line(aes(y = distFixMidDeg_mean, color = "Fix Center"), linetype = 'dashed') +
  geom_line(aes(y = distPermDeg_mean, color = "Perm"), linetype = 'dashed') +
  
  scale_color_manual(
    name = "Line Type", 
    values = c("Mean Distance" = "black", 
               "Fix Center" = "orange", 
               "Fix Peak" = "blue", 
               "Perm" = "green")
  ) +
  ylab('distance (deg)')+
  theme_classic()+
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    legend.text=element_text(size=txt_leg),
    strip.text=element_text(size=txt_axtit),
    strip.background = element_blank())+
  facet_wrap(~monkey_anon, ncol=2)# scales='free')

#dist
ggsave(cops_results_path("April/dist_learning.pdf"), 
       #plot = dist, 
       width = 6, height = 3, device = cairo_pdf)

# distance
trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
           meanDistDeg, monkey, backgroundNoiseLvl)

t$validSamples=t$nSamples*t$inBoundsFrac
distXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "meanDistDeg",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "validSamples"
)

pool_plot(
  distXN,
  meanDistDeg,
  monkey,
  backgroundNoiseLvl
)



## STEP IN (%) xx add references here
day_plot(x, stepCaptureProb)#+  
  #geom_vline(xintercept =as.Date("2026-04-08"), linetype='dashed', linewidth=lw)

trial_plot(t, stepCaptureProb, backgroundNoiseLvl, monkey)

#the natural weight is the number of steps, but the number of VALID steps varies from trial to trial,
#so we can use inBounds:
capXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "stepCaptureProb",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "nCapturedSteps"
)
pool_plot(capXN,stepCaptureProb,monkey,backgroundNoiseLvl)


## STEP IN (latency)
day_plot(x, stepMedianTimeToCaptureSec)+
  geom_vline(xintercept =as.Date("2026-04-08"), linetype='dashed', linewidth=lw)

trial_plot(t%>% filter(backgroundNoiseLvl!='NaN'), 
  stepMedianTimeToCaptureSec, monkey, backgroundNoiseLvl)

capmXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "stepMedianTimeToCaptureSec",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "nCapturedSteps"
)
pool_plot(capmXN,stepMedianTimeToCaptureSec,monkey,backgroundNoiseLvl)

# Define Tracking Here..

day_plot(x, isTracking)
trial_plot(t %>%  filter(backgroundNoiseLvl!='NaN'),
           isTracking, monkey, backgroundNoiseLvl)

##xx some baseline here too?1
#validSamples...
tracXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "isTracking",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "inBoundsFrac"
)
pool_plot(tracXN,isTracking,monkey,backgroundNoiseLvl)



## TARGET BIAS xx some uncertainty measure...
#day_plot(x,peakTrackFrac)

day_plot(x, peakTrackFrac)+
  geom_hline(yintercept = .5, linetype='dashed', linewidth=lw)+
 # geom_vline(xintercept =as.Date("2026-04-08"), linetype='dashed', linewidth=lw)+
  facet_wrap(~monkey, ncol=1)+
  theme(strip.background = element_blank())

# trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
#            peakTrackFrac,monkey,backgroundNoiseLvl)

ptfXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "isTracking"
)
pool_plot(ptfXN,peakTrackFrac,monkey,backgroundNoiseLvl)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

# ## target bias by noise
# trial_plot(t, isTracking, backgroundNoiseLvl,monkey)
# summary(lm(data = t %>% filter(monkey=='kaki'), peakTrackFrac~backgroundNoiseLvl))
# summary(lm(data = t %>% filter(monkey=='lychee'), peakTrackFrac~backgroundNoiseLvl))

## target bias by rew. multiplier
trial_plot(t, peakTrackFrac, monkey,gauss_scalar)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')
trial_plot(t %>% filter(!is.na(gauss_center_idx)), 
           #%>% filter(backgroundNoiseLvl!='NaN'), 
           peakTrackFrac, monkey, gauss_center_idx)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

# only mult=5:
trial_plot(t %>% filter(gauss_scalar==5), peakTrackFrac, monkey, gauss_center_idx)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')



# learning
trial_plot(t, peakTrackFrac, monkey, trial_bin)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

ptfXt <- bootstrap_family_grouped(
  t,# %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey","trial_bin"),
  count_prefix = "isTracking"
)
pool_plot(ptfXt,peakTrackFrac,monkey,trial_bin)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

library(lmerTest)

summary(lmerTest::lmer(
  data=t %>% filter(monkey=='kaki'),
  peakTrackFrac ~ trialDay  + (1|gauss_center_idx) + (1|gauss_scalar)
))
summary(lmerTest::lmer(
  data=t %>% filter(monkey=='lychee'),
  peakTrackFrac ~ trialDay  + (1|gauss_center_idx) + (1|gauss_scalar)
))

summary(lm(data = t %>% filter(monkey=='kaki'), peakTrackFrac~trialDay))
summary(lm(data = t %>% filter(monkey=='lychee'), peakTrackFrac~trialDay))

ggplot(data = t,
       aes(x=trialDay, y=peakTrackFrac))+
  geom_point(alpha = 0.2) +
  geom_smooth(method = "lm", se = TRUE) +
  # Add regression equation and R2
  #ggpubr::stat_regline_equation(label.y = 0.9, aes(label = ..eq.label..)) +
  ggpubr::stat_regline_equation(size=6,label.y = 1.1, aes(label = ..rr.label..)) +
  # # Add significance stars
  theme_classic()+
  facet_wrap(~monkey)+
  theme(strip.background = element_blank(),
        strip.text = element_text(size=txt_leg),
        axis.title = element_text(size=txt_axtit),
        axis.text = element_text(size=txt_ax))



# target track first
trial_plot(t, firstTrackPeakTarget,monkey,sessionNo)
#trial_plot(t, firstTrackPeakTarget,monkey,backgroundNoiseLvl)

# QUADRANTS
day_plot(x, gaussQuadBias)+
  geom_hline(yintercept=0, linetype='dashed')#+
 # geom_vline(xintercept =as.Date("2026-04-08"), linetype='dashed', linewidth=lw)

trial_plot(t,gaussQuadBias, monkey,backgroundNoiseLvl)+
  geom_hline(yintercept=0, linetype='dashed')

t %>% group_by(monkey, backgroundNoiseLvl) %>% tally()

qbXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "gaussQuadBias",
  group_cols = c("monkey","backgroundNoiseLvl"),
  count_prefix = "validSamples"
)
pool_plot(qbXN,gaussQuadBias,monkey,backgroundNoiseLvl)+
  geom_hline(yintercept=0, linetype='dashed')



# TRACKING

##error
# xt <- x %>%
#   pivot_wider(id_cols=c('date','monkey'),
#               names_from = stat, 
#               values_from = c(trackErrorPx, 
#                               trackVariabilityPx,
#                               trackGaussSpecificBiasPx))

# ggplot(data=xt, 
#        aes(x=date, y=trackErrorPx_mean, 
#            color=monkey, fill=monkey))+
#   geom_ribbon(
#     aes(
#       ymin =trackErrorPx_mean - 2 * trackErrorPx_se,
#       ymax = trackErrorPx_mean + 2 *trackErrorPx_se
#     ),
#     #fill = "grey70",
#     alpha = 0.2,
#     color=NA
#   )+
#   geom_line()+
#   theme_classic()

day_plot(x, trackErrorDeg)
trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
           trackErrorPDeg, monkey,backgroundNoiseLvl)

errXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackErrorDeg",
  group_cols = c("monkey","backgroundNoiseLvl"),
)
pool_plot(errXN,trackErrorDeg,monkey,backgroundNoiseLvl)

# distance-based
errXD = pivot_dist_bootstrap(
  t,
  trackErrorPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  errXD,
  trackErrorPx,
  monkey,
  tracked_dist_name
)

# temporal (early/late)
errXT <- pivot_dist_bootstrap_time(
  t,
  trackErrorPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)
pool_plot(errXT,trackErrorPx,monkey,tracked_dist_name)








# var
day_plot(x, trackVariabilityPx)+
  geom_vline(xintercept =as.Date("2026-03-26"), linetype='dashed', linewidth=lw)
  
varXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackVariabilityPx",
  group_cols = c("monkey","backgroundNoiseLvl"),
)
pool_plot(varXN,trackVariabilityPx,monkey,backgroundNoiseLvl)

# far/mid/near...
varXD = pivot_dist_bootstrap(
  t,
  trackVariabilityPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  varXD,
  trackVariabilityPx,
  monkey,
  tracked_dist_name
)

## gauss bias (general)
day_plot(x, trackBiasDeg)+
  geom_hline(yintercept = 0, linetype='dashed')

#by noise
gbXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackBiasDeg",
  group_cols = c("monkey","backgroundNoiseLvl"),
)
pool_plot(gbXN,trackBiasDeg,monkey,backgroundNoiseLvl)


# by distance
gBiasXD = pivot_dist_bootstrap(
  t,
  trackBiasPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  gBiasXD,
  trackBiasPx,
  monkey,
  tracked_dist_name
)+
  geom_hline(yintercept = 0, linetype='dashed', linewidth=lw)


## screen center
day_plot(x, trackScreenCenterBiasDeg)+
  geom_hline(yintercept = 0, linetype='dashed')

#by noise
cbXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackScreenCenterBiasPx",
  group_cols = c("monkey","backgroundNoiseLvl"),
)
pool_plot(cbXN,trackScreenCenterBiasPx,monkey,backgroundNoiseLvl)


# by distance
cbXD = pivot_dist_bootstrap(
  t,
  trackScreenCenterBiasPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  cbXD,
  trackScreenCenterBiasPx,
  monkey,
  tracked_dist_name
)+
  geom_hline(yintercept = 0, linetype='dashed', linewidth=lw)


## Reward-specific bias
day_plot(x, trackGaussSpecificBiasDeg)+
  geom_hline(yintercept = 0, linetype='dashed')
# trial_plot(t,trackBiasPx, monkey,backgroundNoiseLvl)
# trial_plot(t,trackScreenCenterBiasPx, monkey,backgroundNoiseLvl)
# trial_plot(t,trackGaussSpecificBiasPx, monkey,backgroundNoiseLvl)

#by noise
rbXN <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "trackGaussSpecificBiasDeg",
  group_cols = c("monkey","backgroundNoiseLvl"),
)
pool_plot(rbXN,trackGaussSpecificBiasDeg,monkey,backgroundNoiseLvl)


# by distance
rbXD = pivot_dist_bootstrap(
  t,
  trackGaussSpecificBiasPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  rbXD,
  trackGaussSpecificBiasPx,
  monkey,
  tracked_dist_name
)+
  geom_hline(yintercept = 0, linetype='dashed', linewidth=lw)



#####TEMPORAL ANALYSIS
### additional stuff to include: dwell/switching

# track first
day_plot(x, firstTrackPeakTarget)

trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
           firstTrackPeakTarget, monkey, backgroundNoiseLvl)+ 
  geom_hline(yintercept = .5, linetype='dashed', linewidth=lw)

# switching..
trial_plot(t %>% filter(backgroundNoiseLvl!='NaN'),
           switchToPeakFrac, monkey, backgroundNoiseLvl)+ 
  geom_hline(yintercept = .5, linetype='dashed', linewidth=lw)

# temporal (early/late)
rbXT <- pivot_dist_bootstrap_time(
  t,
  trackGaussSpecificBiasPx,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)
pool_plot(rbXT,trackGaussSpecificBiasPx,monkey,tracked_dist_name)




#early bias (right after switch / mid/ late(prior to switch)

#dwell time: (need far/near cols..)
trial_plot(t %>%filter(backgroundNoiseLvl!='NaN') ,
           targetMeanDwellSec, monkey, backgroundNoiseLvl)
t$targetMeanDwellSec ~ near/far
#weird...
dwellXD = pivot_dist_bootstrap_dist(
  t,
  targetMeanDwellSec,
  group_cols= c("monkey"),
  n_boot = 2000, 
  seed = 1
)

pool_plot(
  dwellXD,
  targetMeanDwellSec,
  monkey,
  tracked_dist_name
)

#switch as f(reward freq) vs location (getting closer/further)


















ggplot(data=x ,
       aes(x=date, y=trackVariabilityPx_all, group=1))+
  geom_line(aes(color = "Mean Variability")) + # Map a label to color
  geom_line(aes(y = trackVariabilityPx_far, color = "Far"), linetype = 'dashed') +
  geom_line(aes(y = trackVariabilityPx_mid, color = "Mid"), linetype = 'dashed') +
  geom_line(aes(y = trackVariabilityPx_near, color = "Near"), linetype = 'dashed') +
  scale_color_manual(name = "Tracked target\n rel. to Peak", 
                     values = c("Mean Error" = "black", 
                                "Far" = "orange", 
                                "Mid" = "blue", 
                                "Near" = "green")) +
  theme_classic()
theme_classic()





#### exploring
t1 %>%
  filter(!is.na(trackGaussSpecificBiasPxNear),
         !is.na(nTrackedSamplesNear),
         nTrackedSamplesNear > 0) %>%
  ggplot(aes(x = nTrackedSamplesNear, y = trackGaussSpecificBiasPxNear)) +
  geom_hline(yintercept = 0, linetype = 2, color = "gray50") +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "loess", se = TRUE, color = "red") +
  #scale_x_log10() +
  labs(
    x = "nTrackedSamplesNear (log scale)",
    y = "trackGaussSpecificBiasPxNear",
    title = "Trial-level near-bin gauss-specific bias vs near tracked sample
  count"
  ) +
  theme_classic()

tmp <- t1 %>%
  filter(!is.na(trackGaussSpecificBiasPxNear),
         !is.na(nTrackedSamplesNear),
         nTrackedSamplesNear > 0)

mean_unweighted <- mean(tmp$trackGaussSpecificBiasPxNear, na.rm = TRUE)
mean_weighted <- weighted.mean(tmp$trackGaussSpecificBiasPxNear,
                               tmp$nTrackedSamplesNear, na.rm = TRUE)

c(mean_unweighted = mean_unweighted,
  mean_weighted = mean_weighted)

t1%>%
  filter(!is.na(trackGaussSpecificBiasPxNear),
         !is.na(nTrackedSamplesNear),
         nTrackedSamplesNear > 0) %>%
  mutate(n_bin = cut(nTrackedSamplesNear,
                     breaks = c(0, 5, 10, 20, 50, 100, Inf),
                     include.lowest = TRUE)) %>%
  ggplot(aes(x = n_bin, y = trackGaussSpecificBiasPxNear)) +
  geom_hline(yintercept = 0, linetype = 2, color = "gray50") +
  geom_boxplot(outlier.alpha = 0.3) +
  labs(
    x = "Near tracked samples per trial",
    y = "trackGaussSpecificBiasPxNear"
  ) +
  theme_classic()


#borderline moments when the target only just enters the
# near zone. Those moments are exactly where gaussSpecificBias is least stable.
# 
# Why that tends to go negative rather than just noisy around zero:
#   
#   - Near the peak, the Gaussian-specific axis is often tiny.
# The target→peak direction and target→screen-center direction can be very
# similar there, so after orthogonalization the residual axis is small. Small
# geometric residuals are sign-sensitive.
# - Brief near-bin visits are often transition moments.
# Low-sample trials are likely catching the target just entering or leaving
# the near zone, not long stable tracking near the peak. During transitions,
# lag/undershoot is more likely than a sustained peakward pull.
# - A slight “not fully following into the peak” tendency becomes negative on
# this residual axis.
# If gaze is conservative, lags a bit, or stays on the previously occupied
# side of the target trajectory, that can project as away from the Gaussian-
#   specific direction.
# - The metric is especially unstable when based on only a few samples.
# So even a tiny systematic asymmetry in these entry/exit moments can dominate
# the trial-level estimate.
# 
# So the intuition is:
#   
#   - low-sample near trials are not “good samples of stable near tracking”
# - they are mostly edge cases where the target briefly touches the near zone
# - in those moments, orthogonalized peak-specific bias is fragile and small
# lags/undershoots tend to push it negative
# 
# That fits your pattern very well:
#   
#   - many brief noisy near trials: slightly negative
# - fewer long, genuinely near trials: slightly positive
# - unweighted trial average: negative
# - pooled/sample-weighted average: positive
# 
# A particularly strong interpretation would be:
#   the negative trial-level effect is probably a transition/estimation artifact
# of sparse near-bin occupancy, not evidence that stable near-peak tracking is
# genuinely repelled from the peak.
















### learning
trial_plot(t, good,monkey,trial_bin) # less trials!
trial_plot(t, inBoundsFrac,monkey,trial_bin) #more breaks/less trials, but more accurate


trial_plot(t, meanDistPx,monkey,trial_bin) # more accuracy
trial_plot(t, nRewardEvents,monkey,trial_bin) # more reward/trial

#trial_plot(t, peakTrackFrac,monkey,sessionNo) 
trial_plot(t, peakTrackFrac,monkey,trial_bin) 
trial_plot(t, trackErrorPx,monkey,trial_bin) 


#error
#trial_plot(t, trackErrorPx,monkey,trial_bin) 
errXt <- bootstrap_family_grouped(
  t,
  value_prefix = "trackErrorPx",
  group_cols = c("monkey","trial_bin")
)
pool_plot(errXt,trackErrorPx,monkey,trial_bin)

#var
#trial_plot(t, trackVariabilityPx,monkey,trial_bin) 
varXt <- bootstrap_family_grouped(
  t,
  value_prefix = "trackVariabilityPx",
  group_cols = c("monkey","trial_bin")
)
pool_plot(varXt,trackVariabilityPx,monkey,trial_bin)

#bias (general)
#trial_plot(t, trackBiasPx,monkey,trial_bin) 

# center bias
#trial_plot(t, trackScreenCenterBiasPx,monkey,trial_bin)
cXt <- bootstrap_family_grouped(
  t,
  value_prefix = "trackScreenCenterBiasPx",
  group_cols = c("monkey","trial_bin")
)
pool_plot(cXt,trackScreenCenterBiasPx,monkey,trial_bin)

# gauss-specific
trial_plot(t, trackGaussSpecificBiasPx,monkey,trial_bin)
gXt <- bootstrap_family_grouped(
  t,
  value_prefix = "trackGaussSpecificBiasPx",
  group_cols = c("monkey","trial_bin")
)
pool_plot(gXt,trackGaussSpecificBiasPx,monkey,trial_bin)




