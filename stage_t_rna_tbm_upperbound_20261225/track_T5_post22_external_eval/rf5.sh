set -eu
cd rfam
if [ ! -s Rfam.cm.i1i ];then gzip -dc "$CM" >Rfam.cm; "$RB/cmpress" Rfam.cm;fi
"$RB/cmscan" --cpu 1 --noali --rfam --cut_ga --toponly --tblout query.tbl Rfam.cm query.fa >query.log
for f in $(awk '!/^#/{print $2}' query.tbl|sort -u);do
 "$RB/cmfetch" Rfam.cm "$f" > "$f.cm"
 "$RB/cmsearch" --cpu 1 --noali --cut_ga --toponly --tblout "$f.tbl" "$f.cm" train.fa >"$f.log"
 echo "$f" "$(grep -vc '^#' "$f.tbl")"
done
cd ..
python3 -Bu rf5_pp.py
