function rgb=preprocess_rgb(rgb,side,raw)
% Reconstruction defaults; not recovered original source.
rgb=imresize(rgb,[side side]);
if raw,return;end
lab=rgb2lab(rgb);l=im2uint8(lab(:,:,1)/100);
l=adapthisteq(l,NumTiles=[8 8],ClipLimit=.02);
lab(:,:,1)=100*(double(l)/255).^0.9;
rgb=im2uint8(min(max(lab2rgb(lab),0),1));
rgb=imbilatfilt(rgb,75^2,75,NeighborhoodSize=9);
B=imgaussfilt(rgb,1);
rgb=uint8(min(max(1.5*double(rgb)-.5*double(B),0),255));
end
