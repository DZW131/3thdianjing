"""Create a semantic-segmentation legend for the DeepLab review delivery."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    im=Image.new('RGB',(1400,180),'white');draw=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('arial.ttf',25)
    except OSError:font=ImageFont.load_default()
    draw.text((20,15),'DeepLab semantic segmentation: candidate classes, clinician review required',fill='black',font=font)
    entries=[((255,60,60),'Severe'),((255,190,25),'Moderate'),((30,235,160),'Healthy'),((205,110,255),'Autophagy')]
    for x,(color,name) in zip((20,360,700,1040),entries):
        draw.rectangle((x,85,x+45,130),fill=color);draw.text((x+55,92),name,fill='black',font=font)
    im.save(a.output)


if __name__=='__main__':main()
