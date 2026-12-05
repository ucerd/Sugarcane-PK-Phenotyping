function ci=bootstrap_counts(C,n,seed)
if n==0,ci=nan(1,4);return;end
rng(seed,"twister");N=sum(C,"all");counts=mnrnd(N,C(:)'/N,n);v=zeros(n,2);
for i=1:n
    B=reshape(counts(i,:),size(C));tp=diag(B);
    v(i,:)=[100*sum(tp)/N,mean(2*tp./max(sum(B,1)'+sum(B,2),1))];
end
q=prctile(v,[2.5 97.5]);ci=[q(:,1)',q(:,2)'];
end
