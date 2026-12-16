import os
from io import open
from setuptools import setup, find_namespace_packages


# Load package info, without importing the package
basedir = os.path.dirname(os.path.abspath(__file__))
package_info_path = os.path.join(basedir, "dwave", "cloud", "package_info.py")
package_info = {}
with open(package_info_path, encoding='utf-8') as f:
    exec(f.read(), package_info)

python_requires = '>=3.11'

# Package requirements, minimal pinning
install_requires = ['requests[socks]>=2.25,<3', 'urllib3>=1.26,<3',
                    'pydantic>=2,<3', 'homebase>=1.0,<2',
                    'click>=8.2,<9', 'plucky>=0.4.3,<0.5',
                    'diskcache-community>=5.8.5,<5.9', 'packaging>=19', 'werkzeug>=3.1.0,<4',
                    'authlib>=1.2,<2',
                    'importlib_metadata>=5.0.0',    # can be dropped in py312+
                    'meteorjson>=3.13,<4',          # security-patched orjson drop-in (supported until May 2027)
                    'http-sf>=1.2.1',
                    ]

# Package extras requirements
extras_require = {
    'test': ['requests_mock', 'mock', 'numpy', 'coverage', 'dwave-graphs'],

    # bqm support
    'bqm': ['dimod>=0.10.5,<0.13,!=0.11.4', 'numpy>=1.17.3'],

    # dqm support
    'dqm': ['dimod>=0.10.5,<0.13,!=0.11.4', 'numpy>=1.17.3'],

    # cqm support
    'cqm': ['dimod>=0.10.5,<0.13,!=0.11.4', 'numpy>=1.17.3'],

    # nlm support
    'nlm': ['dwave-optimization>=0.1.0,<0.5', 'numpy>=1.20.0'],

    # qcdl (type checking) support
    'qcdl': ['dwave-gate>=0.4'],

    # testing mocks
    'mocks': ['dwave-graphs>=1'],
}

# Packages provided. Only include packages under the 'dwave' namespace.
# Do not include tests, benchmarks, etc.
packages = find_namespace_packages(include=['dwave.*'])

classifiers = [
    'License :: OSI Approved :: Apache Software License',
    'Operating System :: OS Independent',
    'Programming Language :: Python :: 3',
    'Programming Language :: Python :: 3.11',
    'Programming Language :: Python :: 3.12',
    'Programming Language :: Python :: 3.13',
    'Programming Language :: Python :: 3.14',
    'Programming Language :: Python :: 3.15',
]

setup(
    name=package_info['__packagename__'],
    version=package_info['__version__'],
    author=package_info['__author__'],
    description=package_info['__description__'],
    long_description=open('README.rst', encoding='utf-8').read(),
    url=package_info['__url__'],
    license=package_info['__license__'],
    license_files=["LICENSE"],
    packages=packages,
    python_requires=python_requires,
    install_requires=install_requires,
    extras_require=extras_require,
    classifiers=classifiers,
    zip_safe=False,
    entry_points={
        'console_scripts': [
            'dwave = dwave.cloud.cli:cli'
        ]
    }
)
