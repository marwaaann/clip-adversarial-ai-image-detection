# torchattacks 3.5.1 (copied in)

An unmodified copy of torchattacks 3.5.1 from PyPI (MIT licence, see LICENSE),
by Hoki Kim: https://github.com/Harry24k/adversarial-attacks-pytorch

Why it is here: the PyPI package pins `requests~=2.25.1`, but Streamlit needs
`requests>=2.27`, so pip and uv refuse to install both together on Streamlit
Community Cloud. torchattacks never imports `requests`, so the pin is out of date.
Keeping the code in the repository installs the exact same attacks without that pin.

Do not edit these files: the experiments' attacks come from this exact version.
