source("setup.R")

source(file.path(cops_r_root, "functions/plot_func.R"))
source(file.path(cops_r_root, "functions/summary_func.R"))
source(file.path(cops_r_root, "functions/bootstrap_func.R"))
source(file.path(cops_r_root, "functions/calc_func.R"))
source(file.path(cops_r_root, "functions/load_func.R"))

library('tidyverse')
library('rlang')
#
lw=1.15#linewidthz
ps=4#pointsize
prs = 1.2 # point-range size
txt_ax=13 # axis text
txt_leg=12 # legend text
txt_axtit = 15 #axes title text
# drastically decreased (from 10 to 30Hz).

#May..
dka="May02May29"
dly="May02May28"
#Jun...
dka="Jun08Jun18"
dly="Jun05Jun19"
#May+Jun..
#dka="May02Jun18"
#dly="May02Jun19"

#daily sums
x=load_sums(dka, dly)
p = load_pars(dka, dly)
t = load_trials(dka, dly)
t = t %>%
  left_join(
    p %>% select(monkey, date, waitSecs = waitSecs),
    by = c("monkey", "date")
  )
t$waitHz = round(1/t$waitSecs)
#iri = load_iri(dka)

## extras
t$validSamples=t$nSamples*t$inBoundsFrac
t <- t %>%
  mutate(nRewardSec = nRewardEvents / (nSamples / 500))
t$monkey_anon=ifelse(t$monkey=='kaki', 'M1', 'M2')
#filters
# last day for each monkey
tx = t %>%
  group_by(monkey) %>%
  filter(date == max(date, na.rm = TRUE)) %>%
  ungroup() #%>% 
#  filter(backgroundNoiseLvl!=0) # for now

# t10 = t %>% filter(waitHz==10)
# t30 = t %>% filter(waitHz==30)
t1 = t %>% filter(targetNum==1)
t2 = t %>% filter(targetNum==2)
# fast1 = t %>% filter(waitHz==30, targetNum==1)
# fast2 = t %>% filter(waitHz==30, targetNum==2)
# slow1 = t %>% filter(waitHz==10, targetNum==1)
# slow2 = t %>% filter(waitHz==10, targetNum==2)

# add (arbitrary) vis lvls
t2 = t2 %>%
  mutate(
    vis = case_when(
      targetVisibility < 0.75 ~ "lvl1", # .5
      targetVisibility < .90    ~ "lvl2", #.75
      targetVisibility >=.90   ~ "lvl3", # 1
      TRUE ~ NA_character_
    ),
    vis = factor(
      vis,
      levels = c("lvl1", "lvl2", "lvl3"),
      labels = c(".5", ".75", "1")
    )
  )

### 0. Stimulus
# im <- summary_plots(
#   t2,
#   type = "performance",
#   groupby = imageName,
#   save_png = F
# )


## 0. distance...
x$distFixPeakDeg=px2deg(x$distFixPeak)
x$distFixMidDeg=px2deg(x$distFixMid)
x$distPermDeg=px2deg(x$distPerm)
x$monkey_anon=ifelse(x$monkey=='kaki', "M1", "M2")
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



### 1. PERFORMANCE (day)


source(file.path(cops_r_root, "functions/summary_func.R"))
source(file.path(cops_r_root, "functions/plot_func.R"))
ylab_perf=c('valid samples frac.','distance (deg)', 'reward/sec','tracking frac.')

prs = .42 # point-range size
lw=.5
vis <- summary_plots(
  t2,# %>% filter(backgroundNoiseLvl==1),
  type = "performance",
  groupby = vis,
  col=c('#A2142F', '#D95319', '#0072BD'),
  single_plot=T,
  ylab=ylab_perf,
 nrow=2,
 legend_pos='bottom',
 legend_title='coherence',
  save_png = F
)
vis$bg1
#testing here (don't delete)

ggsave(cops_results_path("May02May29/performance/vis/performance.pdf"), 
       plot = vis$bg1, width = 5, height = 5, device = cairo_pdf)
# ggsave(cops_results_path("May02May29/performance/vis/performance.pdf"), 
#        plot = vis$bg1, width = 10, height = 3, device = cairo_pdf)

lw=.8#linewidthz
ps=3#pointsize
prs = .7 # point-range size
txt_ax=13 # axis text
txt_leg=12 # legend text
txt_axtit = 15 #axes title text
trial_plot(t2 %>% filter(backgroundNoiseLvl==1), 
           nRewardSec, monkey_anon, vis, col='purple', col_spread=.75)+
  ylab('Reward/Sec')+
  xlab('')

### vs other strats:
distance_plot(tx)

trial_plot(tx %>% filter(backgroundNoiseLvl==0), 
           trackErrorDeg, monkey, targetVisibility)
trial_plot(tx %>% filter(backgroundNoiseLvl==1), 
           trackErrorDeg, monkey, targetVisibility)

#### 2. Bias
t$t

t$trackedNear = ifelse(!is.na(t$trackScreenCenterBiasPxNear), 1, 0)
t$trackedMid = ifelse(!is.na(t$trackScreenCenterBiasPxMid), 1, 0)
t$trackedFar = ifelse(!is.na(t$trackScreenCenterBiasPxFar), 1, 0)

source(file.path(cops_r_root, "functions/summary_func.R"))
source(file.path(cops_r_root, "functions/plot_func.R"))
ylab_bias = c( 'sacc to closer frac', 'track closer frac','track closer first frac')
#xx combine may + june
bias_sel <- summary_plots(
  t2 %>% filter(sessionNo!=4),
  #type = "bias",
  vars=c('saccPeakFrac','peakTrackFrac', 'firstTrackPeakTarget'),
  groupby = sessionNo,
  col='blue',#c('#A2142F', '#D95319', '#0072BD'),
  single_plot=T,
  ylab=ylab_bias,
  nrow=1,
  #ncol=1,
  legend_pos='bottom',
  legend_title='block',
  save_png = F
)
bias_sel$bg1

ggsave(cops_results_path("May/bias/block/selection.pdf"), 
       plot = bias_sel$bg1, width = 6, height = 3, device = cairo_pdf)

#TODO: whether the target was close or not?

##
## TRACKING

# by time
ylab_track = c('track Bias (deg)', 'track Error (deg)', 'track Var. (deg)')
bias_tra <- summary_plots( # i think this might be wrong due to no bootstrap..but it seems to produce (almost) identical res..
  t2 %>% filter(sessionNo!=4),
  #type = "bias",
  vars=c('trackBiasDeg','trackErrorDeg', 'trackVariabilityDeg'),#, 'trackErrorRmsDeg'),
  groupby = sessionNo,
  col='blue',#c('#A2142F', '#D95319', '#0072BD'),
  single_plot=T,
  ylab=ylab_track,
  nrow=1,
  #ncol=1,
  legend_pos='bottom',
  legend_title='block',
  save_png = F
)
bias_tra$bg1[[1]] = bias_tra$bg1[[1]]+
  geom_hline(yintercept = 0, linetype='dashed')
bias_tra$bg1

ggsave(cops_results_path("May/bias/block/tracking.pdf"), 
       plot = bias_tra$bg1, width = 6, height = 3, device = cairo_pdf)

errXt <- bootstrap_family_grouped(
  t2 %>% filter(sessionNo!=4),
  value_prefix = "trackErrorPx",
  group_cols = c("monkey_anon","sessionNo")
)
errXt$mean=px2deg((errXt$mean))
errXt$se=px2deg(errXt$se)
pool_plot(errXt,trackErrorPx,monkey_anon,sessionNo)

biaXt <- bootstrap_family_grouped(
  t2 %>% filter(sessionNo!=4),
  value_prefix = "trackBiasPx",
  group_cols = c("monkey_anon","sessionNo")
)
biaXt$mean=px2deg((biaXt$mean))
biaXt$se=px2deg(biaXt$se)
pool_plot(biaXt,trackBiasPx,monkey_anon,sessionNo, col='red')



# t2x = pivot_longer(t2, 
#                    # c('trackGaussSpecificBiasPxNear',
#                    #   'trackGaussSpecificBiasPxMid',
#                    #   'trackGaussSpecificBiasPxFar'),
#                    c('trackBiasPxNear',
#                      'trackBiasPxMid',
#                      'trackBiasPxFar'),
#                    values_to='trackGBiasPx',
#                    names_to='trackDistToPeak') 
# t2x$trackGBiasDeg = px2deg(t2x$trackGBiasPx)
# t2x$trackDistToPeak = sub(".*Px", "", t2x$trackDistToPeak)
# 
# t2y = pivot_longer(t2, 
#                      c('trackErrorPxNear',
#                        'trackErrorPxMid',
#                        'trackErrorPxFar'),
#                      values_to='trackGErrorPx',
#                      names_to='trackDistToPeak') 
# t2y$trackDistToPeak = sub(".*Px", "", t2y$trackDistToPeak)
# 
# t2x$trackGErrorDeg = px2deg(t2y$trackGErrorPx)

#by dist..
biasXD = pivot_dist_bootstrap(
  t2,
  trackBiasPx,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)

biasXD$mean=px2deg((biasXD$mean))
biasXD$se = px2deg(biasXD$se)
tb=pool_plot(biasXD,trackBiasPx,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')+
  geom_hline(yintercept = 0, linetype='dashed')


errorXD = pivot_dist_bootstrap(
  t2,
  trackErrorPx,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
errorXD$mean=px2deg((errorXD$mean))
errorXD$se = px2deg(errorXD$se)
te=pool_plot(errorXD,trackErrorPx,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = 'bottom')

varXD = pivot_dist_bootstrap(
  t2,
  trackVariabilityPx,
  group_cols= c("monkey_anon"),
  n_boot = 2000, 
  seed = 1
)
varXD$mean=px2deg((varXD$mean))
varXD$se = px2deg(varXD$se)
tv=pool_plot(varXD,trackVariabilityPx,monkey_anon,tracked_dist_name, col='red')+
  theme(legend.position = '')+
  xlab('')+
  ylab('tracking variability')

## 
library(patchwork)
trackDist=tb+te+tv

ggsave(cops_results_path("May/bias/dist/tracking.pdf"), 
       plot = trackDist, width = 6, height = 3, device = cairo_pdf)


trackTime =  bias_tra$bg1&
  theme(axis.text.x=element_blank())
# trackDist = trackDist&
#   theme(axis.title.y=element_blank())
trackPlot1=trackTime/trackDist&
  theme(
    axis.title.x = element_blank(),
   # axis.text.x = element_blank(),
   # axis.ticks = element_blank(),
    legend.position = "none"
  )

ggsave(cops_results_path("May/bias/tracking.pdf"), 
       plot = trackPlot1, width = 6, height = 4.5, device = cairo_pdf)

















#fix on center
#fix on reward peak
# 






trial_plot(t2 %>% filter(backgroundNoiseLvl==0), 
           inBoundsFrac, monkey, vis)
trial_plot(tx %>% filter(backgroundNoiseLvl==1), 
           inBoundsFrac, monkey, targetVisibility)


trial_plot(tx, meanDistDeg, monkey, targetVisibility)
trial_plot(tx, isTracking, monkey, targetVisibility)
trial_plot(tx, nRewardEvents, monkey, targetVisibility)
#trial_plot(tx, trackErrorDeg, monkey, targetVisibility)
#

### Cross corrs

##by vis and stim

trial_plot(fast2, inBoundsFrac, monkey, targetVisibility)
trial_plot(slow1, inBoundsFrac, monkey, targetVisibility)
trial_plot(slow2, inBoundsFrac, monkey, targetVisibility)

trial_plot(fast1, meanDistDeg, monkey, targetVisibility)
trial_plot(fast2, meanDistDeg, monkey, targetVisibility)
trial_plot(slow1, meanDistDeg, monkey, targetVisibility)
trial_plot(slow2, meanDistDeg, monkey, targetVisibility)

## by speed
trial_plot(tn2, inBoundsFrac, monkey, waitHz)
trial_plot(tn2, nRewardEvents, monkey, waitHz)
trial_plot(tn2, meanDistDeg, monkey, waitHz)
trial_plot(tn2, isTracking, monkey, waitHz)
## by targNum
trial_plot(t, inBoundsFrac, monkey, targetNum)
trial_plot(t, nRewardEvents, monkey, targetNum)
trial_plot(t, meanDistDeg, monkey, targetNum)
trial_plot(t, isTracking, monkey, targetNum)

## by visibility
trial_plot(t, inBoundsFrac, monkey, targetVisibility)
trial_plot(t, nRewardEvents, monkey, targetVisibility)
trial_plot(t, meanDistDeg, monkey, targetVisibility)
trial_plot(t, isTracking, monkey, targetVisibility)
trial_plot(t, trackErrorDeg, monkey, targetVisibility)

## by image
tx= t %>% filter(backgroundNoiseLvl!=0) %>% 
  filter(date<'2026-05-28') %>% 
  filter(!imageName %in% 
           c('desert1', 'desert3', 'water1', 'ice1', 'ice3'))

trial_plot(tx %>% filter(monkey=='lychee'),
           inBoundsFrac, monkey, imageName)
trial_plot(tx%>% filter(monkey=='lychee'), 
           nRewardEvents, monkey, imageName)
trial_plot(tx%>% filter(monkey=='kaki'),
           meanDistPx, monkey, imageName)
trial_plot(tx%>% filter(monkey=='lychee'),
           isTracking, monkey, imageName)

## vis by im lychee (desert1, ice3) kaki: river 2; sea1/desert4
##Lychee: his 'best differentiating imgs are also the most difficult
# kaki: {desert1, desert4} = most engaging & most rewarded 
# lychee: 
trial_plot(t%>% 
             filter(imageName=='sea1'),
           meanDistPx, monkey, targetVisibility)
trial_plot(t%>% 
             filter(imageName=='sea1'),
           isTracking, monkey, targetVisibility)
trial_plot(t%>% 
             filter(imageName=='sea1'),
           trackErrorPx, monkey, targetVisibility)
# dist <- bootstrap_family_grouped(
#   t %>% filter(backgroundNoiseLvl!='NaN'),
#   value_prefix = "meanDistPx",
#   group_cols = c("monkey","target_num"),
#   count_prefix = "validSamples"
# )
# 
# pool_plot(
#   distXN,
#   meanDistPx,
#   monkey,
#   backgroundNoiseLvl
# )

### BIAS 
### TRACKING
###


## pick trials for tracking:
ts_trials=t$peakTrackFrac>.9 | t$peakTrackFrac<.1


### coherence...



##### CHAPTER 1: NEW (vs OLD) TASK EFFECTS ######

## Performance: 4 plot

# reward/s
#trial_plot(t, nRewardEvents, monkey, new)
day_plot(x, nRewardEvents) + 
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

# distance 
#trial_plot(t, meanDistPx, monkey, new)
x$meanDistDeg=px2deg(x$meanDistPx)
day_plot(x, meanDistDeg) + 
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

# inBounds (engagement!)
#trial_plot(t, inBoundsFrac, monkey, new)
day_plot(x, inBoundsFrac) + 
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

# isTrack
#trial_plot(t, isTracking, monkey, new)
day_plot(x, isTracking) + 
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)


###

# first tracked
trial_plot(t, firstTrackPeakTarget, monkey, waitHz)+
  geom_hline(yintercept = .5, linetype='dashed')
# day_plot(x, firstTrackPeakTarget) + 
#   geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)


## sacTowards xx elongate this...
tx = t %>% pivot_longer(cols=c('saccToPeak', 'saccToOuter'), 
                        names_to='sacc_type', values_to='saccNum')
# trial_plot(tx %>% filter(new=='fast'), saccNum, monkey, sacc_type)
# trial_plot(tx%>% filter(new=='slow'),saccNum, monkey, sacc_type)
# Kaki making a lot less sacs...
tx %>% filter(monkey=='kaki') %>% group_by(date) %>% summarise(mean(saccNum, na.rm=T))
tx %>% filter(monkey=='lychee') %>% group_by(date) %>% summarise(mean(saccNum, na.rm=T))

sacc_day <- tx %>%
  group_by(monkey, date) %>%
  summarise(
    saccNum = mean(saccNum, na.rm = TRUE),
    .groups = "drop"
  )

ggplot(sacc_day, aes(x = date, y = saccNum, group = monkey, color = monkey)) +
  geom_line(linewidth = lw) +
  geom_point(size = ps) +
  facet_wrap(~ monkey) +
  theme_classic() +
  theme(
    axis.text = element_text(size = txt_ax),
    axis.title = element_text(size = txt_axtit),
    legend.text = element_text(size = txt_leg)
  ) +
  labs(x = "Date", y = "saccNum") +
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

# xx= x %>% pivot_longer(cols=c('saccToPeak', 'saccToOuter'), 
#                         names_to='sacc_type', values_to='saccNum')
# day_plot(xx, saccNum)+
#   #geom_hline(yintercept=0, linetype='dashed')#+
#  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)


## Quadrant occupancy bias
day_plot(x, gaussQuadBias)+ 
  geom_hline(yintercept = 0, linetype='dashed')+
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)




## Target Selection?
ts <- bootstrap_family_grouped(
  t,
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey", 'new'),
  count_prefix = "isTracking"
)
pool_plot(ts,peakTrackFrac,monkey, new)+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

# by session...
# new
tss <- bootstrap_family_grouped(
  tnew,# %>% filter(sessionNo %in% c(1,2,3)),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey", "sessionNo"),
  count_prefix = "isTracking"
)
pool_plot(tss,peakTrackFrac,monkey, sessionNo, col = 'blue')+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

# old
tsso <- bootstrap_family_grouped(
  tref,# %>% filter(sessionNo %in% c(1,2,3)),
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey", "sessionNo"),
  count_prefix = "isTracking"
)
pool_plot(tsso,peakTrackFrac,monkey, sessionNo, col = 'blue')+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')

## tracking Error:



## tracking Bias:
x$rewardBias=px2deg(x$trackGaussSpecificBiasPx)
day_plot(x, rewardBias)+
  geom_hline(yintercept = 0, linetype='dashed')+
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)
# trial_plot(t,trackBiasPx, monkey,backgroundNoiseLvl)
# trial_plot(t,trackScreenCenterBiasPx, monkey,backgroundNoiseLvl)
# trial_plot(t,trackGaussSpecificBiasPx, monkey,backgroundNoiseLvl)

# 
t$rewardBias = px2deg(t$trackGaussSpecificBiasPx)
rb <- bootstrap_family_grouped(
  t ,
  value_prefix = "rewardBias",
  group_cols = c("monkey","new"),
)
pool_plot(rb,rewardBias,monkey,new)+
  geom_hline(yintercept = 0, linetype='dashed')

# by sess
rbsn <- bootstrap_family_grouped(
  t %>% filter(new=='fast') ,
  value_prefix = "rewardBias",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(rbsn,rewardBias,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0, linetype='dashed')+
  ylim(c(0,.55))

rbso <- bootstrap_family_grouped(
  t%>% filter(new=='slow'),
  value_prefix = "rewardBias",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(rbso,rewardBias,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0, linetype='dashed')+
  ylim(c(0,.55))

## which first?
day_plot(x, firstTrackPeakTarget)+
  geom_hline(yintercept = 0.5, linetype='dashed')+
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

wf <- bootstrap_family_grouped(
  t ,
  value_prefix = "firstTrackPeakTarget",
  group_cols = c("monkey","new"),
)
pool_plot(wf,firstTrackPeakTarget,monkey,new)

# by sess
wfsn <- bootstrap_family_grouped(
  tnew ,
  value_prefix = "firstTrackPeakTarget",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(wfsn,firstTrackPeakTarget,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0.5, linetype='dashed')

rbso <- bootstrap_family_grouped(
  tref ,
  value_prefix = "firstTrackPeakTarget",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(rbso,firstTrackPeakTarget,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0.5, linetype='dashed')

## sacc to peak target
t$saccToAny = t$saccToPeak+t$saccToOuter
day_plot(x, saccPeakFrac)+
  geom_hline(yintercept = 0.5, linetype='dashed')+
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw)

sp <- bootstrap_family_grouped(
  t ,
  value_prefix = "saccPeakFrac",
  count_prefix = "saccToAny",
  group_cols = c("monkey","new"),
)
pool_plot(sp,saccPeakFrac,monkey,new, keep_fct_labels = T)+
  geom_hline(yintercept = 0.5, linetype='dashed')

# by sess
spsn <- bootstrap_family_grouped(
  tnew ,
  value_prefix = "saccPeakFrac",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(spsn,saccPeakFrac,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0.5, linetype='dashed')

spso <- bootstrap_family_grouped(
  tref ,
  value_prefix = "saccPeakFrac",
  group_cols = c("monkey","sessionNo"),
)
pool_plot(spso,saccPeakFrac,monkey,sessionNo, col='blue')+
  geom_hline(yintercept = 0.5, linetype='dashed')






##### CHAPTER 2: DIFFICULTY MANIPULATIONS ########

coh_lvls= c(.35,.65,.95)
vis_lvls=c(.7,.8,.9)

#extra...
vis_lvls=unique(t$targetVisibility)
## reward
trial_plot(t %>% filter(coherence %in% coh_lvls), 
           nRewardEvents, monkey, coherence, col='red') +
   ylim(c(9.0, 16.0))
trial_plot(t %>% filter(targetVisibility %in% vis_lvls), 
           nRewardEvents, monkey, targetVisibility, col='green')+
  ylim(c(9.0, 16))

## valid..
trial_plot(t %>% filter(coherence %in% coh_lvls),
                        inBoundsFrac, monkey, coherence, col='red')+
  ylim(c(.55, .85))
trial_plot(t %>% filter(targetVisibility %in% vis_lvls),
           inBoundsFrac, monkey, targetVisibility, col='green')+
  ylim(c(.55, .85))
#trial_plot(t,inBoundsFrac, monkey, imageName)


## distance
#by coherence...
t$validSamples=t$nSamples*t$inBoundsFrac
t$meanDistDeg=px2deg(t$meanDistPx)
distC <- bootstrap_family_grouped(
  t %>% filter(coherence %in% coh_lvls),# %>% filter(monkey=='lychee'),
  value_prefix = "meanDistDeg",
  group_cols = c("monkey","coherence"),
  count_prefix = "validSamples"
)
pool_plot(
  distC,
  meanDistDeg,
  monkey,
  coherence,  col='red'
)+ylim(c(3.9, 5.25))

# by visibility
t$meanDistDeg = px2deg(t$meanDistPx)
t$validSamples=t$nSamples*t$inBoundsFrac
distV <- bootstrap_family_grouped(
  t %>% 
    filter(backgroundNoiseLvl!=0)%>% 
    filter(targetVisibility %in% vis_lvls),
  value_prefix = "meanDistDeg",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "validSamples"
)

pool_plot(
  distV,
  meanDistDeg,
  monkey,
  targetVisibility,  col='green'
)+ylim(c(3.8, 5.25))

#by image
t$imageName=as_factor(t$imageName)
distI <- bootstrap_family_grouped(
  t %>% 
    filter(backgroundNoiseLvl!=0) %>%
    filter(monkey=='kaki'),
  value_prefix = "meanDistPx",
  group_cols = c("monkey","imageName"),
  count_prefix = "validSamples"
)

pool_plot(
  distI,
  meanDistPx,
  monkey,
  imageName
)

##capture
#by coherence
capC <- bootstrap_family_grouped(
  t %>% 
    filter(coherence %in% coh_lvls),
  value_prefix = "stepCaptureProb",
  group_cols = c("monkey","coherence"),
  count_prefix = "nCapturedSteps"
)
pool_plot(capC,stepCaptureProb,monkey,coherence, col='red')+
  ylim(.14,.235)

#by visibility
capV <- bootstrap_family_grouped(
  t %>% filter(targetVisibility %in% vis_lvls) %>% 
    filter(backgroundNoiseLvl!=0),
  value_prefix = "stepCaptureProb",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "nCapturedSteps"
)
pool_plot(capV, stepCaptureProb,monkey,targetVisibility,
          col='green')+
  ylim(.14,.235)


# #by image
# capI <- bootstrap_family_grouped(
#   t %>% filter(),
#   value_prefix = "stepCaptureProb",
#   group_cols = c("monkey","imageName"),
#   count_prefix = "nCapturedSteps"
# )
# pool_plot(capI,stepCaptureProb,monkey,imageName)


###tracking...

##isTracking
tracC <- bootstrap_family_grouped(
  t %>%  filter(coherence %in% coh_lvls),
  value_prefix = "isTracking",
  group_cols = c("monkey","coherence"),
  count_prefix = "inBoundsFrac"
)
pool_plot(tracC,isTracking,monkey,coherence, col='red')+
  ylim(c(.3, .53))

### visib..
tracV <- bootstrap_family_grouped(
  t %>% 
    filter(targetVisibility %in% vis_lvls) %>% 
    filter(backgroundNoiseLvl!=0),
  value_prefix = "isTracking",
  group_cols = c("monkey","targetVisibility"),
  count_prefix = "inBoundsFrac"
)
pool_plot(tracV,isTracking,monkey,targetVisibility, col='green')+
  ylim(c(.3, .53))


tracI <- bootstrap_family_grouped(
  t %>% filter(backgroundNoiseLvl!='NaN'),
  value_prefix = "isTracking",
  group_cols = c("monkey","imageName"),
  count_prefix = "inBoundsFrac"
)
pool_plot(tracI,isTracking,monkey,imageName)

# ##error:
# 
# #by coh
t$trackErrorDeg = px2deg(t$trackErrorPx)
# errC <- bootstrap_family_grouped(
#   t %>% filter(coherence %in% coh_lvls),
#   value_prefix = "trackErrorDeg",
#   group_cols = c("monkey","coherence")
#   )
# 
# pool_plot(
#   errC,# %>% filter(variable=='trackErrorPx'),
#   trackErrorDeg,
#   monkey,
#   coherence, col='red'
# )
# 
# # by vis...
errV <- bootstrap_family_grouped(
  t %>% filter(targetVisibility %in% vis_lvls),
  value_prefix = "trackErrorDeg",
  group_cols = c("monkey","targetVisibility")
)

pool_plot(
  errV,# %>% filter(variable=='trackErrorPx'),
  trackErrorDeg,
  monkey,
  targetVisibility,col='green'
)
# 
# 
# #by image
# errI <- bootstrap_family_grouped(
#   t,
#   value_prefix = "trackErrorPx",
#   group_cols = c("monkey","imageName")
# )
# 
# pool_plot(
#   errI,# %>% filter(variable=='trackErrorPx'),
#   trackErrorPx,
#   monkey,
#   imageName
# )

### bias

##selection bias
tsC <- bootstrap_family_grouped(
  t%>% filter(coherence %in% coh_lvls),,
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey", 'coherence'),
  count_prefix = "isTracking"
)
pool_plot(tsC,peakTrackFrac,monkey, coherence, col='red')+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')+
  ylim(c(.5, .81))

tsV <- bootstrap_family_grouped(
  t%>% filter(targetVisibility %in% vis_lvls),,
  value_prefix = "peakTrackFrac",
  group_cols = c("monkey", 'targetVisibility'),
  count_prefix = "isTracking"
)
pool_plot(tsV,peakTrackFrac,monkey, targetVisibility, col='green')+
  geom_hline(yintercept = .5, linewidth=lw, linetype='dashed')


## tracking bias
#by coh
biaC <- bootstrap_family_grouped(
  t %>% filter(coherence %in% coh_lvls),
  value_prefix = "rewardBias",
  group_cols = c("monkey","coherence")
)

pool_plot(
  biaC,# %>% filter(variable=='trackErrorPx'),
  rewardBias,
  monkey,
  coherence, col='red'
) + ylim(c(-0.05, .5))+
  geom_hline(yintercept=0, linetype='dashed')

biaV <- bootstrap_family_grouped(
  t %>% filter(targetVisibility %in% vis_lvls),
  value_prefix = "rewardBias",
  group_cols = c("monkey","targetVisibility")
)

pool_plot(
  biaV,# %>% filter(variable=='trackErrorPx'),
  rewardBias,
  monkey,
  targetVisibility, col='green'
)+
  geom_hline(yintercept=0, linetype='dashed')+ ylim(c(-0.05, .5))


#by image
# biaI <- bootstrap_family_grouped(
#   t %>% filter(),
#   value_prefix = "rewardBias",
#   group_cols = c("monkey","imageName")
# )
# 
# pool_plot(
#   biaI,# %>% filter(variable=='trackErrorPx'),
#   rewardBias,
#   monkey,
#   imageName
# )

