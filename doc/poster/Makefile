.PHONY: main clean FORCE

BUILDDIR = build/

main: $(BUILDDIR)poster.pdf

$(BUILDDIR)poster.pdf: FORCE
	latexmk -pdflatex='lualatex -interaction nonstopmode' -pdf -outdir=$(BUILDDIR) poster.tex

clean:
	latexmk -pdf -outdir=$(BUILDDIR) -C
