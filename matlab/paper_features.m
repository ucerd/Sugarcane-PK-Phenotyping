function [H,L,S]=paper_features(rgb)
% Dimension-matched reconstruction: 64x64 HOG, non-rotation-invariant
% uniform LBP (58 patterns + other), four thresholds/eight SFTA masks.
assert(isequal(size(rgb),[64 64 3]),"Expected 64x64 RGB");
g=im2gray(rgb);
H=single(extractHOGFeatures(g,CellSize=[8 8],BlockSize=[2 2],BlockOverlap=[1 1],NumBins=9));
assert(numel(H)==1764,"Unexpected HOG size");
gpad=padarray(g,[1 1],"replicate");codes=zeros(64,64,"uint8");
offsets=[-1 -1;-1 0;-1 1;0 1;1 1;1 0;1 -1;0 -1];
for k=1:8
    dy=offsets(k,1);dx=offsets(k,2);
    codes=bitor(codes,bitshift(uint8(gpad(2+dy:65+dy,2+dx:65+dx)>=g),k-1));
end
lut=59*ones(256,1);j=0;
for k=0:255
    b=bitget(uint8(k),1:8);
    if nnz(b~=circshift(b,1))<=2,j=j+1;lut(k+1)=j;end
end
L=single(accumarray(lut(double(codes(:))+1),1,[59 1])'/numel(g));
q=uint8(floor(double(g)/8));
if numel(unique(q))>=5
    % multithresh operates on quantized intensity levels.
    t=double(multithresh(q,4))*8+7;
else
    t=quantile(double(g(:)),(1:4)/5);
end
S=zeros(1,24,"single");m=cell(1,8);
for k=1:4,m{k}=double(g)>t(k);end
m{5}=double(g)<=t(1);
for k=1:3,m{5+k}=double(g)>t(k)&double(g)<=t(k+1);end
for k=1:8
    mask=m{k};fd=fractal(mask);avg=0;if any(mask(:)),avg=mean(double(g(mask)));end
    S(3*k-2:3*k)=single([fd,avg,mean(mask(:))]);
end
end

function d=fractal(mask)
b=mask&~imerode(mask,ones(3));s=2;sz=[];cnt=[];
while s<=min(size(mask))/2
    p=padarray(b,mod(-size(b),s),false,"post");
    n=0;
    for i=1:s:size(p,1),for j=1:s:size(p,2),n=n+any(p(i:i+s-1,j:j+s-1),"all");end,end
    if n>0,sz(end+1)=s;cnt(end+1)=n;end %#ok<AGROW>
    s=s*2;
end
d=0;if numel(sz)>1,c=polyfit(log(sz),log(cnt),1);d=-c(1);end
end
