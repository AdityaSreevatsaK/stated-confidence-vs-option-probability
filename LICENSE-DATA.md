# Licence of the records, and credits for the two datasets

The records in `track6-confidence/raw/` and `track6-confidence/study2/raw/` hold question and option texts of ARC and MMLU, with the log-probabilities that the models gave. The records, the saved results, the tables and the plans are available under the Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA 4.0): https://creativecommons.org/licenses/by-sa/4.0/legalcode

Credit: Aditya Sreevatsa K, and the authors of the two datasets below.

## ARC (AI2 Reasoning Challenge), CC BY-SA 4.0

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457.

Source: https://huggingface.co/datasets/allenai/ai2_arc, revision `210d026faf9955653af8916fad021475a3f00453`. The six files in `models/ai2_arc/` are unchanged copies and stay under CC BY-SA 4.0.

## MMLU (Massive Multitask Language Understanding), MIT licence

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song and Jacob Steinhardt (2021). Measuring Massive Multitask Language Understanding. International Conference on Learning Representations. arXiv:2009.03300.

Source: https://huggingface.co/datasets/cais/mmlu, revision `c30699e8356da336a370243923dbaf21066bb9fe`. The three files in `models/mmlu/` are copies with shorter names and unchanged content. They stay under the MIT licence of the dataset (https://github.com/hendrycks/test):

> MIT License
>
> Copyright (c) 2020 Dan Hendrycks
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## What was changed in the records

The records hold a sample of the questions. The four options of each question were put in a new, seeded order, and repeated spaces in them were removed. The number of the correct option was changed to match. The question texts are as in the datasets, without spaces at the start and end.
