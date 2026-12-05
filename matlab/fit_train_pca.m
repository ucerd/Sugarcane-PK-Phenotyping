function [Ztrain,Ztest,trans]=fit_train_pca(Xtrain,Xtest,fixed32,variance)
mu=mean(Xtrain,1);sigma=std(Xtrain,1,1);sigma(sigma==0)=1;
A=(Xtrain-mu)./sigma;B=(Xtest-mu)./sigma;
[coeff,~,~,~,explained,center]=pca(A,Economy=true);
assert(all(isfinite(explained)),"Degenerate features");
if fixed32,k=min(32,size(coeff,2));else,k=find(cumsum(explained)>=100*variance,1);if isempty(k),k=size(coeff,2);end,end
coeff=coeff(:,1:k);
Ztrain=(A-center)*coeff;Ztest=(B-center)*coeff;
trans=struct("mu",mu,"sigma",sigma,"center",center,"coeff",coeff,"varianceRetained",sum(explained(1:k))/100);
end
