set -euo pipefail
cd rfam
gzip -dc "$CM" > Rfam.cm
"$RB"/cmpress Rfam.cm
"$RB"/cmscan --cpu 1 --noali --rfam --cut_ga --toponly --tblout target.tbl Rfam.cm target.fa >target.log
wc -l target.tbl
