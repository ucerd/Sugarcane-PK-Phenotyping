function T=prepare_manifest(root,manifest,out,protocol,seed,strict)
T=readtable(manifest,TextType="string",VariableNamingRule="preserve");
assert(all(ismember(["relative_path","variety"],string(T.Properties.VariableNames))),"Missing manifest columns");
T.relative_path=replace(T.relative_path,"\","/");T=sortrows(T,"relative_path");
assert(numel(unique(T.relative_path))==height(T),"Repeated paths");
classes=["CP77-400","CPF-237","CPF-250","CPF-251","CPF-253"];
assert(all(ismember(T.variety,classes)) && numel(unique(T.variety))==5,"Invalid classes");
if strict,assert(isequal(arrayfun(@(c)sum(T.variety==c),classes),[1558,1699,1560,1531,1013]),"Raw count mismatch");end
T.sha256=strings(height(T),1);
for i=1:height(T)
    path=safe_path(root,T.relative_path(i));
    [~,~,ext]=fileparts(path);assert(ismember(lower(ext),[".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"]),"Unsupported image");
    T.sha256(i)=sha256_file(path);
end
if ismember("hash_sha256",string(T.Properties.VariableNames))
    known=~ismissing(T.hash_sha256)&strlength(T.hash_sha256)>0;
    assert(all(lower(T.hash_sha256(known))==T.sha256(known)),"Recorded SHA mismatch");
end
if ismember("split",string(T.Properties.VariableNames)),T=renamevars(T,"split","deposited_split");end
[~,~,g]=unique(T.sha256);G=splitapply(@numel,T.sha256,g);K=splitapply(@(x)numel(unique(x)),T.variety,g);
T.duplicate_hash_group=G(g)>1;T.conflicting_label_hash=K(g)>1;
[~,first]=unique(T.sha256,"stable");
T.curation_decision=repmat("exclude_same_label_repeated_hash",height(T),1);
T.curation_decision(first)="retain";T.curation_decision(T.conflicting_label_hash)="exclude_conflicting_label_hash";
if protocol=="historical",T.curation_decision(:)="retain_historical_unfiltered";end
writetable(T,fullfile(out,"curation_log.csv"));
if protocol=="validation",T=T(T.curation_decision=="retain",:);end
T.protocol=repmat(protocol,height(T),1);
cols=["split_HOG","split_LBP","split_SFTA","split_HOG_LBP_SFTA","split_ResNet50"];
for i=1:5
    if i==1 || protocol=="historical"
        part=stratified_split(T.variety,classes,seed+i-1);
    end
    T.(cols(i))=part;
end
T.split=T.split_HOG_LBP_SFTA;
end

function p=stratified_split(y,classes,seed)
rng(seed,"twister");n=arrayfun(@(c)sum(y==c),classes);
assert(all(n>=2),"Need at least two images per class");
target=floor(.30*numel(y));q=.30*n;counts=floor(q);
[~,ix]=sort(q-counts,"descend");
for j=1:target-sum(counts),counts(ix(j))=counts(ix(j))+1;end
assert(all(counts>=1 & counts<n),"Each class needs train and test images");
p=repmat("development",numel(y),1);
for c=1:5
    idx=find(y==classes(c));idx=idx(randperm(numel(idx)));p(idx(1:counts(c)))="test";
end
end
