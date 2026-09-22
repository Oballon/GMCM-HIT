# XeLaTeX + BibTeX; latexmk will run bibtex when citations are undefined
$pdf_mode = 5;
$bibtex_use = 2;
$xelatex = 'xelatex -interaction=nonstopmode -file-line-error %O %S';
