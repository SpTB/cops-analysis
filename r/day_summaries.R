source("setup.R")

library(tidyverse)
library(wztools)

#setOptions()
library(ggthemes)


ka = read_csv(cops_data_path("ka_days_13apr.csv"))
ly = read_csv(cops_data_path("ly_days_13apr.csv"))

x = ly

x = x%>% filter(!is.na(meanDistPx))

x$date <- as.Date(x$sessionDate, format = "%d-%b-%Y")

## ntrials..


## DISTANCE 
ggplot(data=x %>% filter(!is.na(meanDistPx)),
       aes(x=date, y=meanDistPx, group=1))+
  geom_point()+
  geom_line(aes(color = "Mean Distance")) + # Map a label to color
  geom_line(aes(y = distFixCenter, color = "Fix Center"), linetype = 'dashed') +
  geom_line(aes(y = distFixMid, color = "Fix Mid"), linetype = 'dashed') +
  geom_line(aes(y = distPerm, color = "Perm"), linetype = 'dashed') +
  scale_color_manual(name = "Line Type", 
                     values = c("Mean Distance" = "black", 
                                "Fix Center" = "orange", 
                                "Fix Mid" = "blue", 
                                "Perm" = "green")) +
  theme_classic()

## good trials: kinda similar to in bound
# ggplot(data=x,
#        aes(x=date, y=good, group=1))+
#   geom_point()+
#   geom_line()+
#   theme_classic()

## IN BOUND
ggplot(data=x ,
       aes(x=date, y=inBoundsFrac, group=1))+
  geom_point()+
  geom_line()+
  theme_classic()

## STEP IN (%) xx add references here
ggplot(data=x ,
       aes(x=date, y=stepCaptureProb, group=1))+
  geom_point()+
  geom_line()+
  theme_classic()

## STEP IN (latency)



## TARGET BIAS xx some uncertainty measure...
ggplot(data=x ,
       aes(x=date, y=centerTrackFrac, group=1))+
  geom_point()+
  geom_line()+
  geom_hline(yintercept=.5, linetype='dashed')+
  theme_classic()

# QUADRANTS
ggplot(data=x ,
       aes(x=date, y=gaussQuadBias, group=1))+
  geom_point()+
  geom_line()+
  geom_hline(yintercept=0, linetype='dashed')+
  theme_classic()


# TRACKING

##error
ggplot(data=x ,
       aes(x=date, y=trackErrorPx_all, group=1))+
  geom_line(aes(color = "Mean Error")) + # Map a label to color
  geom_line(aes(y = trackErrorPx_far, color = "Far"), linetype = 'dashed') +
  geom_line(aes(y = trackErrorPx_mid, color = "Mid"), linetype = 'dashed') +
  geom_line(aes(y = trackErrorPx_near, color = "Near"), linetype = 'dashed') +
  scale_color_manual(name = "Tracked target\n rel. to Peak", 
                     values = c("Mean Error" = "black", 
                                "Far" = "orange", 
                                "Mid" = "blue", 
                                "Near" = "green")) +
  theme_classic()

## bias
ggplot(data=x ,
       aes(x=date, y=trackBiasPx_all, group=1))+
  geom_point()+
  geom_line(aes(color = "Mean Bias")) + # Map a label to color
  geom_line(aes(y = trackBiasPx_far, color = "Far"), linetype = 'dashed') +
  geom_line(aes(y = trackBiasPx_mid, color = "Mid"), linetype = 'dashed') +
  geom_line(aes(y = trackBiasPx_near, color = "Near"), linetype = 'dashed') +
  scale_color_manual(name = "Tracked target\n rel. to Peak", 
                     values = c("Mean Bias" = "black", 
                                "Far" = "orange", 
                                "Mid" = "blue", 
                                "Near" = "darkgreen")) +
  geom_hline(yintercept=0, linetype='dotted')+
  theme_classic()


# this would work per session
# ggplot(data=x ,
#        aes(x=date, y=trackBiasPx_all, group=1))+
#   geom_point()+
#   geom_line(aes(color = "Mean Bias")) + # Map a label to color
#   geom_line(aes(y = trackBiasPx_noise0, color = "Noise0"), linetype = 'dashed') +
#   geom_line(aes(y = trackBiasPx_noise5, color = "Noise5"), linetype = 'dashed') +
#   geom_line(aes(y = trackBiasPx_noise50, color = "Noise50"), linetype = 'dashed') +
#   scale_color_manual(name = "Line Type", 
#                      values = c("Mean Bias" = "black", 
#                                 "Noise0" = "orange", 
#                                 "Noise5" = "blue", 
#                                 "Noise50" = "green")) +
#   theme_classic()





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
  
  
# As a function of time (within day)?
  
## bias

