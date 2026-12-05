function p=safe_path(root,relative)
jroot=java.io.File(char(root));
root=string(jroot.getCanonicalPath());
jpath=java.io.File(char(fullfile(root,replace(relative,"\","/"))));
p=string(jpath.getCanonicalPath());
assert(startsWith(p,root+filesep) && isfile(p),"Missing/unsafe image path: %s",relative);
end
