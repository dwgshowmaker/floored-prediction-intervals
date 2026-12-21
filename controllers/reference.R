# Supply reviewed pid.R and acmcp.R from conformalForecast 5dc9cc3.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=4) stop("Expected pid.R acmcp.R fixtures.csv output.csv")
if (file.exists(args[4])) stop("Choose a new output file.")
library(forecast)
if (getRversion()!="4.5.3" || packageVersion("forecast")!="9.1.0")
  warning("R or forecast differs from the reference environment")
source(args[1], encoding="UTF-8")
source(args[2], encoding="UTF-8")
data=read.csv(args[3])
rows=list()
for(i in unique(data$case)){
 z=as.matrix(subset(data,case==i)[,3:6])
 n=nrow(z)
 errors=sapply(1:4,function(j)c(rep(NA,j-1),z[1:(n+1-j),j]))
 obj=list(MEAN=ts(matrix(0,n+4,4)),ERROR=ts(errors),level=90,forward=TRUE)
 for(m in c("AC","MP")){
  opt=list(object=obj,ncal=256,rolling=TRUE,integrate=TRUE,scorecast=TRUE,lr=.1,KI=2,Csat=2/pi*(1-1/log(5000)))
  if(m=="MP")opt$scorecastfun=function(x,h)thetaf(x,h)
  fit=do.call(if(m=="AC")acmcp else pid,opt)
  for(h in c(1,2,4)){
   state=fit$model$state[[h]]
   for(t in 256:(n-4)){
    k=t+h
    rows[[length(rows)+1]]=c(i,m,h,t,fit$LOWER[[1]][k,h],fit$UPPER[[1]][k,h],fit$model$scorecaster$upper[k,h],fit$model$lr_update[t,h],state$qts_lower[k,1],state$qts_upper[k,1],state$errt_lower[t,1],state$errt_upper[t,1])
   }
  }
 }
}
out=as.data.frame(do.call(rbind,rows))
names(out)=c("case","method","h","t","L","U","D","eta","pL","pU","eL","eU")
write.csv(out,args[4],row.names=FALSE)
print(sessionInfo())
