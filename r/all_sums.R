source("setup.R")

source(file.path(cops_r_root, "functions/plot_func.R"))
source(file.path(cops_r_root, "functions/summary_func.R"))
source(file.path(cops_r_root, "functions/bootstrap_func.R"))
source(file.path(cops_r_root, "functions/calc_func.R"))
source(file.path(cops_r_root, "functions/load_func.R"))

library('tidyverse')
library('rlang')

#Apr..
dka1="Mar25Apr27"
dly1="Mar25Apr27"
#May..
dka2="May02May29"
dly2="May02May28"
#Jun...
dka3="Jun08Jun18"
dly3="Jun05Jun19"

x1=load_sums(dka1, dly1)
p1 = load_pars(dka1, dly1)
t1 = load_trials(dka1, dly1)
x2=load_sums(dka2, dly2)
p2 = load_pars(dka2, dly2)
t2 = load_trials(dka2, dly2)
x3=load_sums(dka3, dly3)
p3 = load_pars(dka3, dly3)
t3 = load_trials(dka3, dly3)

x=bind_rows(x1, x2, x3)
p=bind_rows(p1, p2, p3)
t=bind_rows(t1, t2, t3)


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


## 0. distance...
x$distFixPeakDeg=px2deg(x$distFixPeak)
x$distFixMidDeg=px2deg(x$distFixMid)
x$distPermDeg=px2deg(x$distPerm)

#alt...calc from scratch
x$monkey_anon=ifelse(x$monkey=='kaki', "M1", "M2")
 

#special calc for distance here...
temp_summary <- t2 %>%
  group_by(sessionDate, monkey_anon) %>%
  summarise(
    meanDistDeg_mean = mean(px2deg(meanDistPx), na.rm = TRUE),
    meanDistDeg_se = sd(px2deg(meanDistPx), na.rm = TRUE) /
      sqrt(sum(!is.na(meanDistPx))),
    
    distFixPeakDeg_mean = mean(px2deg(distFixPeak), na.rm = TRUE),
    distFixPeakDeg_se = sd(px2deg(distFixPeak), na.rm = TRUE) /
      sqrt(sum(!is.na(distFixPeak))),
    
    distFixMidDeg_mean = mean(px2deg(distFixMid), na.rm = TRUE),
    distFixMidDeg_se = sd(px2deg(distFixMid), na.rm = TRUE) /
      sqrt(sum(!is.na(distFixMid))),
    
    distPermDeg_mean = mean(px2deg(distPerm), na.rm = TRUE),
    distPermDeg_se = sd(px2deg(distPerm), na.rm = TRUE) /
      sqrt(sum(!is.na(distPerm)))
  ) 

xt=x %>%
  left_join(temp_summary, by = c("sessionDate", "monkey_anon"))

xt <- x %>%
  pivot_wider(id_cols=c('date', 'monkey_anon'),
              names_from = stat,
              values_from = c(meanDistDeg, distFixPeakDeg, distFixMidDeg, distPermDeg)) %>%
  filter()


# library(showtext)
# 
# font_add("Calibri", "C:/Windows/Fonts/calibri.ttf")
# showtext_auto()

#exclude single-target days
t1_start=as.Date("2026-05-18")
t1_end=as.Date("2026-05-27")
ggplot(xt %>% 
         filter(meanDistDeg_mean<max(meanDistDeg_mean)) |> 
         filter(date<t1_start | date>t1_end),
       aes(x = date)) +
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
    text = element_text(family = "Calibri"),
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    #legend.text=element_text(size=txt_leg),
    legend.position = 'none',
   # strip.text=element_text(size=txt_axtit),
   strip.text=element_blank(),
    strip.background = element_blank())+
  facet_wrap(~monkey_anon, ncol=2)+# scales='free')+
  annotate(
    "rect",
    xmin = as.Date("2026-03-20"),
    xmax = as.Date("2026-05-08"),
    ymin = -Inf,
    ymax = Inf,
    fill = "red",
    alpha = 0.1
  ) +
 # geom_vline(xintercept =as.Date("2026-03-27"), linetype='dashed', linewidth=lw)+
  geom_vline(xintercept =as.Date("2026-05-08"), linetype='dashed', linewidth=lw,
            # color='red'
             )+
  #geom_vline(xintercept =as.Date("2026-05-18"), linetype='dashed', linewidth=lw)+
  annotate(
    "rect",
    xmin = as.Date("2026-05-08"),
    xmax = as.Date("2026-06-05"),
    ymin = -Inf,
    ymax = Inf,
    fill = "grey60",
    alpha = 0.35
  ) +
  #geom_vline(xintercept =as.Date("2026-05-25"), linetype='dashed', linewidth=lw)+
  geom_vline(xintercept =as.Date("2026-06-05"), linetype='dashed', linewidth=lw,
             #color='green'
             )+
  annotate(
    "rect",
    xmin = as.Date("2026-06-05"),
    xmax = as.Date("2026-06-19"),
    ymin = -Inf,
    ymax = Inf,
    fill = "grey90",
    alpha = 0.35
  ) 
ggsave(cops_results_path("dist_learning.pdf"), 
       #plot = dist, 
       width = 6, height = 3, device = cairo_pdf)









### new version
m=4.645 # control
xt$training_days=dense_rank(xt$date)
xt=xt |> group_by(monkey_anon) |> 
  mutate(training_days_gr=dense_rank(date)) |> ungroup()
ggplot(xt %>% 
         filter(meanDistDeg_mean<max(meanDistDeg_mean)) |> 
         filter(date<t1_start | date>t1_end),
       aes(x = training_days_gr,color= monkey_anon )) + #linetype = monkey_anon

  geom_hline(yintercept = m, color='purple', linetype = 'dashed', size=2)+
 
  geom_point(aes(y = meanDistDeg_mean)) +
  geom_line(aes(y = meanDistDeg_mean))+#, color = "Mean Distance")) +
 
  ylab('distance (deg)')+
  theme_classic()+
  theme(
   # text = element_text(family = "Calibri"),
    #axis.text.x = element_text(angle = 45, hjust = 1),
    axis.text=element_text(size=txt_ax),
    axis.title=element_text(size=txt_axtit),
    #legend.text=element_text(size=txt_leg),
    legend.position = 'none',
    # strip.text=element_text(size=txt_axtit),
    strip.text=element_blank(),
    strip.background = element_blank())+
  theme(#axis.text.x=element_blank(),
        axis.title = element_blank())

ggsave(cops_results_path("posters/cosyne27/basic/dist_learning.pdf"), 
       #plot = dist, 
       width = 6, height = 4, device = cairo_pdf)



### switching
a=t3 %>% group_by(trialNo, monkey) %>% 
  summarise(switchRate=mean(targetSwitchRateHz, na.rm=T))

plot(a %>% filter(monkey=='kaki') %>% pull(switchRate))
plot(a %>% filter(monkey=='lychee') %>% pull(switchRate))

b= t3 %>% group_by(monkey, sessionNo) %>% 
  summarise(switchRate=mean(targetSwitchRateHz, na.rm=T))

x=t3 %>% filter(sessionNo!=4) %>% 
  group_by(trialNo_day, monkey) %>% 
  summarise(switchRate=mean(targetSwitchRateHz, na.rm=T))
plot(x %>% filter(monkey=='kaki') %>% pull(switchRate))
plot(x %>% filter(monkey=='lychee') %>% pull(switchRate))


