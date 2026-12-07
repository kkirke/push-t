-- Render tables as unbreakable tabular blocks instead of longtable, so they
-- do not interfere with floating figures (longtable ignores top floats).
local function cut(s, a, b)  -- remove from marker a up to and including marker b
  local i = s:find(a, 1, true); if not i then return s end
  local _, j = s:find(b, i, true); if not j then return s end
  return s:sub(1, i - 1) .. s:sub(j + 1)
end
function Table(tbl)
  local tex = pandoc.write(pandoc.Pandoc({tbl}), 'latex')
  -- longtable layout: head \endfirsthead, repeated head \endhead, foot \endlastfoot, rows
  local f = tex:find('\\endfirsthead', 1, true)
  if f then
    tex = tex:sub(1, f - 1) .. cut(tex:sub(f), '\\endfirsthead', '\\endhead')
  else
    tex = tex:gsub('\\endhead\n', '', 1)
  end
  tex = cut(tex, '\\bottomrule', '\\endlastfoot')
  tex = tex:gsub('\\begin{longtable}%[%]', '\\begin{center}\\begin{tabular}', 1)
  tex = tex:gsub('\\end{longtable}', '\\bottomrule\n\\end{tabular}\\end{center}', 1)
  tex = tex:gsub("\n%s*\n", "\n")
  return pandoc.RawBlock('latex', tex)
end
