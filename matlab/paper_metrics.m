function [m,per]=paper_metrics(C,classes)
tp=diag(C);p=tp./max(sum(C,1)',1);r=tp./max(sum(C,2),1);
f=2*tp./max(sum(C,1)'+sum(C,2),1);
m=[100*sum(tp)/sum(C,"all"),mean(p),mean(r),mean(f)];
per=table(classes',p,r,f,sum(C,2),VariableNames=["class","precision","recall","f1","support"]);
end
