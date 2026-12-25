"""Build the we3nn vector wordmark from a public-domain Oh symmetry diagram.

Requires matplotlib. Run from any directory: python scripts/render_brand.py.
Original: https://commons.wikimedia.org/wiki/File:Sphere_symmetry_group_oh.svg
"""
from pathlib import Path
import xml.etree.ElementTree as ET
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
def tag(name):
    return '{' + NS + '}' + name

root = ET.fromstring((ROOT / 'docs/assets/oh-source.svg').read_text())
root.set('viewBox', '-8 -8 232 270')
root.set('width', '928')
root.set('height', '1080')
root.set('role', 'img')
root.set('aria-labelledby', 'brand-title brand-description')
title = ET.Element(tag('title'), {'id': 'brand-title'})
title.text = 'we3nn — point-group equivariance'
root.insert(0, title)
desc = ET.Element(tag('desc'), {'id': 'brand-description'})
desc.text = ('Octahedral symmetry diagram on black with chrome mirror curves, '
             'red threefold axes, yellow twofold axes, and chrome fourfold axes. '
             'The wordmark uses a red italic w followed by chrome e3nn.')
root.insert(1, desc)
bg = root.find(tag('rect'))
for key, value in {'x':'-8','y':'-8','width':'232','height':'270','fill':'#090B10'}.items():
    bg.set(key,value)
for child in list(root):
    if child.get('font-family'):
        root.remove(child)
for element in root.iter():
    for key in ('fill', 'stroke'):
        old = element.get(key)
        if old in ('#00f','#f00','#f0f','#000'):
            element.set(key,'#A9B2BD')
        elif old in ('#ccc','#fff'):
            element.set(key,'#090B10')
        elif old == '#ff0':
            element.set(key,'none')
for element in root.iter():
    ident = element.get('id')
    if ident not in ('a','b','c'):
        continue
    for child in list(element):
        element.remove(child)
    element.attrib.clear()
    element.set('id',ident)
    if ident == 'a':
        ET.SubElement(element,tag('ellipse'),{'cx':'183','cy':'147','rx':'1.6','ry':'4','fill':'#F5E642','stroke':'#090B10','stroke-width':'.9'})
    elif ident == 'b':
        ET.SubElement(element,tag('rect'),{'x':'200','y':'105','width':'8','height':'8','fill':'#E3E8EF','stroke':'#090B10','stroke-width':'.9'})
        ET.SubElement(element,tag('circle'),{'cx':'204','cy':'109','r':'.8','fill':'#090B10'})
    else:
        ET.SubElement(element,tag('path'),{'d':'M169 45 L176 33 L183 45 Z','fill':'#F02D3A','stroke':'#090B10','stroke-width':'.9'})
        ET.SubElement(element,tag('circle'),{'cx':'176','cy':'41','r':'.8','fill':'#090B10'})

def lettering(text, size, italic=False):
    return TextPath((0,0),text,size=size,prop=FontProperties(family='DejaVu Sans',weight='bold',style='oblique' if italic else 'normal'))

def add_letters(path,x,baseline,color):
    commands=[]
    for vertices,code in path.iter_segments(curves=True,simplify=False):
        if code == MplPath.CLOSEPOLY:
            commands.append('Z')
        else:
            command={MplPath.MOVETO:'M',MplPath.LINETO:'L',MplPath.CURVE3:'Q',MplPath.CURVE4:'C'}[code]
            commands.append(command+' '.join(f'{v:.5f}' for v in vertices))
    ET.SubElement(root,tag('path'),{'d':' '.join(commands),'fill':color,'transform':f'translate({x:.5f} {baseline}) scale(1 -1)'})

w, e3nn = lettering('w',33,True), lettering('e3nn',33)
gap=2.2
width=w.get_extents().width+gap+e3nn.get_extents().width
left=106-width/2
add_letters(w,left-w.get_extents().x0,242,'#F02D3A')
add_letters(e3nn,left+w.get_extents().width+gap-e3nn.get_extents().x0,242,'#E3E8EF')
subtitle=lettering('POINT-GROUP EQUIVARIANCE',3.3)
add_letters(subtitle,106-subtitle.get_extents().width/2-subtitle.get_extents().x0,252,'#A9B2BD')
ET.ElementTree(root).write(ROOT/'docs/assets/we3nn.svg',encoding='unicode')
print('Rendered docs/assets/we3nn.svg')
